"""Servidor web (FastAPI) do assistente do quarto: só rotas, senha e tradução de erros.

Toda a lógica está nos outros módulos (estado.py, respostas_regras.py, firebase_rest.py); aqui só ligamos as peças.

Rotas (o contrato completo está no README):
    GET  /saude      {"ok": true}                      sem senha, sem dados (para checar se o servidor está de pé)
    GET  /           a página web/index.html           com senha
    GET  /estado     leitura, contexto, linha do dia    com senha
    POST /perguntar  {"texto": "..."}                  com senha
    POST /atividade  {"atividade": "academia"}         com senha
    GET  /painel     a página web/painel.html          com senha
    GET  /painel/dados  histórico dos últimos 7 dias resumido (servidor/painel.py)   com senha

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
import time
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
from datetime import timedelta

from servidor import estado as es
from servidor import memoria as mem
from servidor import painel as pn
from servidor import respostas_regras as rr
from servidor.firebase_rest import ClienteFirebase
from servidor.respostas_modelo import ResponderPadrao

logger = logging.getLogger("servidor.app")

RAIZ = Path(__file__).resolve().parents[1]
CAMINHO_CONFIG = RAIZ / "config.yaml"
CAMINHO_ROTINA = RAIZ / "rotina.yaml"
PASTA_WEB = RAIZ / "web"

VARIAVEL_SENHA = "SENHA_ACESSO"
PAINEL_CACHE_S = 120         # o painel resume uma semana: recalcular a cada 2 min basta e poupa o Firebase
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
M_MEMORIA = "Não entendi o que guardar. Tente contar de novo."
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


def _resposta_erro(status: int, detalhe: str, headers: Optional[Mapping[str, str]] = None) -> JSONResponse:
    return _resposta_json({"detalhe": detalhe}, status, headers)


def _resposta_padrao_http(status: int) -> str:
    return {404: M_NAO_ENCONTRADO, 405: M_METODO}.get(status, M_INTERNO if status >= 500 else "Pedido não aceito.")


# ======================================================================================
# A aplicação
# ======================================================================================
def criar_app(
    *,
    env: Optional[Mapping[str, str]] = None,
    senha: Optional[str] = None,
    firebase=None,
    cfg: Optional[dict] = None,
    rotina: Optional[ro.Rotina] = None,
    relogio: Optional[Callable[[], datetime]] = None,
    responder: ResponderFn = rr.responder,
    pasta_web: Optional[Path] = None,
) -> FastAPI:
    """Monta o app. Tudo que não for passado é carregado na primeira chamada que precisar (os testes injetam tudo).

    `responder(texto, estado, cfg)` devolve {resposta, origem_resposta, incerteza, intencao}. O `app` do módulo usa
    o Transformer treinado (pasta modelo/) com as regras de reserva; aqui o padrão continua sendo as regras, para
    os testes não dependerem de arquivos. Se a resposta trouxer `atividade_relatada`, o servidor registra a
    atividade no Firebase e devolve `atividade_registrada` (true/false); a chave `atividade_relatada` não sai na API.
    """
    app = FastAPI(title="Assistente do quarto", docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    cache: dict = {}
    trava = threading.Lock()
    agora_local = relogio or (lambda: datetime.now(ro.FUSO_LOCAL))
    pagina = (pasta_web or PASTA_WEB) / "index.html"
    pagina_painel = (pasta_web or PASTA_WEB) / "painel.html"
    painel_cache: dict = {}

    def _variaveis() -> Mapping[str, str]:
        return os.environ if env is None else env

    def _uma_vez(chave: str, construir: Callable[[], Any]):
        with trava:
            if chave not in cache:      # se construir() falhar, nada fica guardado e a próxima chamada tenta de novo
                cache[chave] = construir()
            return cache[chave]

    def _cliente_firebase():
        if firebase is not None:
            return firebase

        def construir():
            try:
                return ClienteFirebase.de_ambiente(_variaveis())
            except ValueError as e:     # a mensagem só tem NOMES de variáveis; vai para o log, não para o cliente
                logger.error("Firebase sem configuração: %s", e)
                raise _Falha(503, M_SEM_FIREBASE) from None
        return _uma_vez("firebase", construir)

    def _config() -> dict:
        if cfg is not None:
            return cfg

        def construir():
            try:
                return carregar_config()
            except (OSError, ValueError) as e:
                logger.error("config.yaml: %s", e)
                raise _Falha(503, M_CONFIG) from None
        return _uma_vez("cfg", construir)

    def _rotina() -> ro.Rotina:
        if rotina is not None:
            return rotina

        def construir():
            try:
                return ro.ler_rotina(str(CAMINHO_ROTINA))
            except (OSError, ValueError) as e:
                logger.error("rotina.yaml: %s", e)
                raise _Falha(503, M_CONFIG) from None
        return _uma_vez("rotina", construir)

    def _autorizar(request: Request) -> None:
        esperada = validar_senha_configurada(senha if senha is not None else _variaveis().get(VARIAVEL_SENHA))
        if not senha_confere(senha_do_cabecalho(request.headers.get("authorization")), esperada):
            raise _Falha(401, M_NAO_AUTORIZADO, {"WWW-Authenticate": f'Basic realm="{REALM}", charset="UTF-8"'})

    async def _bloqueante(funcao: Callable, *args):
        """Roda `funcao` em outra thread e traduz as falhas: ErroFirebase vira 503, o resto vira 500."""
        try:
            return await run_in_threadpool(funcao, *args)
        except _Falha:
            raise
        except ErroFirebase as e:
            logger.warning("Firebase: %s", e)
            raise _Falha(503, M_FIREBASE) from None
        except Exception:
            logger.exception("erro inesperado")
            raise _Falha(500, M_INTERNO) from None

    async def _ler_json(request: Request) -> Any:
        anunciado = request.headers.get("content-length", "")
        if anunciado.isascii() and anunciado.isdigit() and int(anunciado) > MAX_CORPO:
            raise _Falha(413, M_GRANDE)
        pedacos, total = [], 0
        async for pedaco in request.stream():      # corpo sem Content-Length também é limitado
            total += len(pedaco)
            if total > MAX_CORPO:
                raise _Falha(413, M_GRANDE)
            pedacos.append(pedaco)
        try:
            return json.loads(b"".join(pedacos))
        except (ValueError, RecursionError):
            raise _Falha(422, M_JSON) from None

    # ---------------------------------------------------------------- tarefas bloqueantes
    def _ler_pagina(caminho: Path = pagina) -> bytes:
        try:
            return caminho.read_bytes()
        except OSError:
            logger.error("página não encontrada: %s", caminho)
            raise _Falha(503, M_PAGINA) from None

    def _painel() -> dict:
        with trava:
            guardado = painel_cache.get("dados")
            if guardado and time.monotonic() - guardado[0] < PAINEL_CACHE_S:
                return guardado[1]
        agora, r, fb = agora_local(), _rotina(), _cliente_firebase()
        inicio, _fim = pn.janela(agora)
        desde = int(inicio.timestamp())
        leituras = fb.leituras_desde(desde)
        avisos = fb.avisos_recentes(desde, es.atividades_validas(r), limite=500)
        dados = pn.montar_painel(leituras, avisos, r, agora)
        with trava:
            painel_cache["dados"] = (time.monotonic(), dados)
        return dados

    def _estado_atual() -> dict:
        agora, r, c, fb = agora_local(), _rotina(), _config(), _cliente_firebase()
        leitura = fb.ultima_leitura()
        desde = max(0, int(agora.timestamp() - r.aviso_validade_h * 3600))
        avisos = fb.avisos_recentes(desde, es.atividades_validas(r))
        estado = es.montar_estado(leitura, r, avisos, agora, c)
        try:                                   # a memória é um extra: sem ela a Aura continua respondendo
            memoria = fb.ler_memoria() if hasattr(fb, "ler_memoria") else {}
        except ErroFirebase as e:
            logger.warning("memória indisponível: %s", e)
            memoria = {}
        hoje = agora.astimezone(ro.FUSO_LOCAL).date()
        estado["memoria"] = memoria
        estado["hoje"] = hoje.isoformat()
        estado["agora_ts"] = int(agora.timestamp())
        estado["semana_rotina"] = {ro.DIAS[(agora + timedelta(days=k)).weekday()]:
                                   es.linha_do_dia(r, agora + timedelta(days=k)) for k in range(7)}
        ctx = estado.get("contexto") or {}
        if ctx.get("origem") != ro.ORIGEM_AVISO:     # um plano confirmado para agora vale como aviso
            from ia.contexto import periodo_de_hora
            slug = mem.atividade_planejada(memoria, hoje, periodo_de_hora(agora.astimezone(ro.FUSO_LOCAL).hour),
                                           es.atividades_validas(r), rr.nome_atividade)
            if slug:
                estado["contexto"] = {**ctx, "atividade": slug, "origem": ro.ORIGEM_AVISO}
        return estado

    def _responder(texto: str) -> dict:
        estado = _estado_atual()
        resultado = dict(responder(texto, estado, _config()))
        slug = resultado.pop("atividade_relatada", None)
        if slug:
            try:
                resultado["atividade_registrada"] = bool(_registrar(slug))
            except Exception:                  # a resposta já está pronta: falhar ao anotar não pode derrubá-la
                logger.warning("não foi possível registrar a atividade contada na conversa")
                resultado["atividade_registrada"] = False
        return resultado

    def _guardar_memoria(proposta: dict, fala: str, ficha: list) -> str:
        fb = _cliente_firebase()
        chave = fb.gravar_memoria(proposta["tipo"], proposta["item"])
        try:
            fb.registrar_conversa({"fala": fala, "tipo": proposta["tipo"], "item": proposta["item"], "ficha": ficha})
        except Exception:                      # guardar para o treino é um extra
            logger.warning("não foi possível guardar a conversa confirmada")
        return chave

    def _registrar(atividade: str) -> bool:
        validas = es.atividades_validas(_rotina())
        if atividade not in validas:
            return False
        _cliente_firebase().registrar_atividade(atividade, validas)
        return True

    # ---------------------------------------------------------------- erros
    @app.exception_handler(_Falha)
    async def _tratar_falha(_request: Request, exc: _Falha):
        return _resposta_erro(exc.status, exc.detalhe, exc.headers)

    @app.exception_handler(StarletteHTTPException)
    async def _tratar_http(_request: Request, exc: StarletteHTTPException):
        return _resposta_erro(exc.status_code, _resposta_padrao_http(exc.status_code), getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _tratar_resto(_request: Request, exc: Exception):
        logger.error("erro fora das rotas", exc_info=exc)
        return _resposta_erro(500, M_INTERNO)

    # ---------------------------------------------------------------- rotas
    @app.get("/saude")
    async def saude():
        return _resposta_json({"ok": True})

    @app.get("/")
    async def inicio(request: Request):
        _autorizar(request)
        html = await _bloqueante(_ler_pagina)
        return Response(html, media_type="text/html; charset=utf-8", headers={**CABECALHOS, **CABECALHOS_HTML})

    @app.get("/painel")
    async def painel_pagina(request: Request):
        _autorizar(request)
        html = await _bloqueante(_ler_pagina, pagina_painel)
        return Response(html, media_type="text/html; charset=utf-8", headers={**CABECALHOS, **CABECALHOS_HTML})

    @app.get("/painel/dados")
    async def painel_dados(request: Request):
        _autorizar(request)
        return _resposta_json(await _bloqueante(_painel))

    @app.get("/estado")
    async def estado(request: Request):
        _autorizar(request)
        return _resposta_json(await _bloqueante(_estado_atual))

    @app.post("/perguntar")
    async def perguntar(request: Request):
        _autorizar(request)
        dados = await _ler_json(request)
        texto = dados.get("texto") if isinstance(dados, dict) else None
        if not isinstance(texto, str):
            raise _Falha(422, M_SEM_TEXTO)
        if not texto.strip():
            raise _Falha(422, M_TEXTO_VAZIO)
        if len(texto) > MAX_TEXTO:
            raise _Falha(422, M_TEXTO_LONGO)
        return _resposta_json(await _bloqueante(_responder, texto))

    @app.post("/memoria")
    async def memoria(request: Request):
        """Grava o que a pessoa CONFIRMOU (plano, professor ou aula) e guarda a frase para o próximo treino."""
        _autorizar(request)
        dados = await _ler_json(request)
        try:
            limpo = mem.validar(dados.get("proposta") if isinstance(dados, dict) else None)
        except ValueError:
            raise _Falha(422, M_MEMORIA) from None
        fala = dados.get("fala") if isinstance(dados.get("fala"), str) else ""
        ficha = dados.get("ficha")
        from ia.contexto import FICHA_TOKENS, MAX_FICHA
        if not (isinstance(ficha, list) and len(ficha) <= MAX_FICHA and all(t in FICHA_TOKENS for t in ficha)):
            ficha = []                         # ficha estranha: guarda a memória, mas a frase não vira treino
        chave = await _bloqueante(_guardar_memoria, limpo, fala[:MAX_TEXTO], ficha)
        return _resposta_json({"ok": True, "id": chave})

    @app.post("/atividade")
    async def atividade(request: Request):
        _autorizar(request)
        dados = await _ler_json(request)
        nome = dados.get("atividade") if isinstance(dados, dict) else None
        if not isinstance(nome, str):
            raise _Falha(422, M_SEM_ATIVIDADE)
        if not await _bloqueante(_registrar, nome):
            raise _Falha(422, M_ATIVIDADE)
        return _resposta_json({"ok": True})

    return app


app = criar_app(responder=ResponderPadrao())


def main() -> None:
    """Uso local: python -m servidor.app  (exige SENHA_ACESSO e as variáveis FIREBASE_*; fala só com localhost)."""
    import uvicorn
    uvicorn.run("servidor.app:app", host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
