"""Servidor web (FastAPI) do assistente do quarto: só rotas, senha e tradução de erros.

Toda a lógica está nos outros módulos (estado.py, respostas_regras.py, firebase_rest.py); aqui só ligamos as peças.

Rotas (o contrato completo está no README):
    GET  /saude      {"ok": true}                      sem senha, sem dados (para checar se o servidor está de pé)
    GET  /           a página web/index.html           com senha
    GET  /estado     leitura, contexto, linha do dia    com senha
    POST /perguntar  {"texto": "..."}                  com senha
    POST /atividade  {"atividade": "academia"}         com senha

Decisões:
- Senha: HTTP Basic. Só a SENHA conta (o usuário digitado é ignorado), vinda da variável de ambiente
  SENHA_ACESSO (mínimo 8 caracteres). Sem senha configurada o servidor RECUSA tudo (503) em vez de ficar aberto.
  O navegador pergunta a senha ao abrir a página e a reenvia nos pedidos seguintes. Use sempre HTTPS fora do localhost.
- Nada é lido ao importar o módulo: config.yaml, rotina.yaml e as variáveis do Firebase são carregados na primeira
  chamada que precisa deles. Faltou algo => 503 com mensagem em português, nunca um erro de importação.
- Erros viram sempre {"detalhe": "..."} (a página mostra esse texto): 401 senha, 413 corpo grande, 422 pedido
  inválido, 503 Firebase ou configuração, 500 erro nosso. Nenhuma mensagem leva senha, token, chave ou a pergunta.
- Sem estado entre chamadas (a Vercel pode criar e apagar instâncias a qualquer hora): os avisos de atividade
  ficam no Firebase; um login novo por instância é o único custo.
- Os endpoints são `async` só para ler o corpo; tudo que bloqueia (Firebase, arquivos) roda em thread separada.
- /docs, /redoc e /openapi.json ficam desligados (seriam públicos); "/estado/" (com barra) é 404, sem redirecionamento.
"""
import base64
import hashlib
import hmac
import json
import logging
import math
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from coleta import rotina as ro
from coleta.baixar_firebase import ErroFirebase
from servidor import estado as es
from servidor import respostas_regras as rr
from servidor.firebase_rest import ClienteFirebase
from servidor.respostas_modelo import ResponderPadrao

logger = logging.getLogger("servidor.app")

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_CONFIG = RAIZ / "config.yaml"
CAMINHO_ROTINA = RAIZ / "rotina.yaml"
PASTA_WEB = RAIZ / "web"

VARIAVEL_SENHA = "SENHA_ACESSO"
SENHA_MIN = 8
MAX_CORPO = 8 * 1024         # bytes: uma pergunta ou um aviso cabem folgados
MAX_TEXTO = 1000             # caracteres da pergunta (o módulo de respostas só lê os 300 primeiros)
REALM = "Assistente do quarto"

CABECALHOS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"}
# A página é um arquivo único com script e estilo embutidos e só fala com o próprio servidor.
CABECALHOS_HTML = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
}

M_NAO_AUTORIZADO = "Acesso restrito: informe a senha."
M_SEM_SENHA = "O servidor ainda não tem a senha de acesso configurada."
M_SENHA_CURTA = f"A senha de acesso precisa ter pelo menos {SENHA_MIN} caracteres."
M_SEM_FIREBASE = "O servidor ainda não está configurado para acessar o Firebase."
M_FIREBASE = "Não consegui falar com o Firebase agora. Tente de novo em instantes."
M_CONFIG = "Os arquivos de configuração do servidor (config.yaml ou rotina.yaml) estão com problema."
M_PAGINA = "A página do assistente não está no servidor."
M_INTERNO = "Erro interno do servidor."
M_GRANDE = "Pedido grande demais."
M_JSON = "O corpo do pedido precisa ser um JSON válido."
M_SEM_TEXTO = 'Envie a pergunta no campo "texto".'
M_TEXTO_VAZIO = "Escreva ou fale uma pergunta."
M_TEXTO_LONGO = f"A pergunta é longa demais (máximo {MAX_TEXTO} caracteres)."
M_SEM_ATIVIDADE = 'Envie a atividade no campo "atividade".'
M_ATIVIDADE = "Atividade desconhecida."
M_NAO_ENCONTRADO = "Não encontrado."
M_METODO = "Método não permitido nesta rota."

ResponderFn = Callable[[str, dict, dict], dict]


class _Falha(Exception):
    """Erro já traduzido para o cliente: status HTTP + mensagem em português."""

    def __init__(self, status: int, detalhe: str, headers: Optional[Mapping[str, str]] = None) -> None:
        super().__init__(detalhe)
        self.status, self.detalhe, self.headers = status, detalhe, dict(headers or {})


# ======================================================================================
# Senha
# ======================================================================================
def validar_senha_configurada(bruta) -> str:
    """A senha esperada, sem a quebra de linha que costuma vir colada; 503 se faltar ou for curta."""
    if not isinstance(bruta, str):
        raise _Falha(503, M_SEM_SENHA)
    senha = bruta.rstrip("\r\n")
    if not senha.strip():
        raise _Falha(503, M_SEM_SENHA)
    if len(senha) < SENHA_MIN:
        raise _Falha(503, M_SENHA_CURTA)
    return senha


def senha_do_cabecalho(cabecalho) -> Optional[str]:
    """A senha de um cabeçalho 'Authorization: Basic ...', ou None se ele estiver ausente ou malformado."""
    if not isinstance(cabecalho, str):
        return None
    esquema, _, resto = cabecalho.strip().partition(" ")
    if esquema.lower() != "basic":
        return None
    try:
        texto = base64.b64decode(resto.strip(), validate=True).decode("utf-8")
    except ValueError:      # base64 inválido (binascii.Error) e UTF-8 inválido (UnicodeDecodeError) são ValueError
        return None
    _usuario, dois_pontos, senha = texto.partition(":")
    return senha if dois_pontos else None


def senha_confere(enviada: Optional[str], esperada: str) -> bool:
    """Comparação em tempo constante (compara os hashes, que têm sempre o mesmo tamanho)."""
    if enviada is None:
        return False
    return hmac.compare_digest(hashlib.sha256(enviada.encode("utf-8")).digest(),
                               hashlib.sha256(esperada.encode("utf-8")).digest())


# ======================================================================================
# Configuração
# ======================================================================================
def _numero_finito(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def carregar_config(caminho: Path = CAMINHO_CONFIG) -> dict:
    """Lê e confere config.yaml. Limite errado mudaria as categorias sem avisar, então é recusado aqui."""
    with open(caminho, encoding="utf-8") as f:
        try:
            dados = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"{caminho.name}: YAML inválido ({e})") from None
    if not isinstance(dados, dict):
        raise ValueError(f"{caminho.name}: esperado um dicionário no topo")
    for secao in ("temperatura_c", "umidade_pct", "luz"):
        limites = dados.get(secao, {}).get("limites") if isinstance(dados.get(secao), dict) else None
        if not (isinstance(limites, list) and len(limites) == 2 and all(_numero_finito(v) for v in limites)
                and limites[0] < limites[1]):
            raise ValueError(f"{caminho.name}: {secao}.limites precisa ter dois números em ordem crescente")
    if not isinstance(dados["luz"].get("invertido", False), bool):
        raise ValueError(f"{caminho.name}: luz.invertido precisa ser true ou false")
    return dados


# ======================================================================================
# Respostas
# ======================================================================================
def _resposta_json(corpo: Any, status: int = 200, headers: Optional[Mapping[str, str]] = None) -> JSONResponse:
    return JSONResponse(corpo, status_code=status, headers={**CABECALHOS, **(headers or {})})
