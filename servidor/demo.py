"""Modo demonstração: o servidor REAL com o modelo treinado REAL, sem precisar do Firebase.

Para quem avalia o projeto sem as credenciais do Firebase. O app é o mesmo `criar_app` da produção e as respostas
saem do Transformer em modelo/pesos.npz (inferência em NumPy). Só o Firebase é trocado por um banco em memória com
uma leitura de exemplo dos sensores (27,4 °C, 52 % de umidade, luz média). Nada é gravado em lugar nenhum: o que a
conversa "guardar" some quando o processo termina.

Uso:
    uvicorn servidor.demo:app --port 8000                  # site em http://localhost:8000
    docker compose --profile demo up --build demo          # o mesmo, pelo Docker
    python -m servidor.demo "oi aura" "o que eu tenho agora?"   # perguntas pelo terminal, sem servidor

Senha da página: a variável SENHA_ACESSO, ou "demonstracao" se ela não estiver definida.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Iterable, List, Optional, Tuple

from coleta.baixar_firebase import Leitura
from servidor.app import criar_app
from servidor.respostas_modelo import ResponderPadrao

SENHA_DEMO = "demonstracao"
LEITURA_EXEMPLO = {"temp_c": 27.4, "umid_pct": 52.0, "ldr": 2000}


class FirebaseDemo:
    """Banco em memória com a mesma interface que o servidor usa do ClienteFirebase."""

    def __init__(self, relogio=time.time) -> None:
        self._relogio = relogio
        self.avisos: List[Tuple[int, str]] = []
        self.memoria: dict = {}
        self.conversas: List[dict] = []

    def ultima_leitura(self, quantas: int = 1) -> Optional[Leitura]:
        return Leitura(ts=int(self._relogio()) - 20, **LEITURA_EXEMPLO)    # uma leitura de 20 s atrás

    def avisos_recentes(self, desde_ts: int, validas: Optional[Iterable[str]] = None) -> List[Tuple[int, str]]:
        permitidas = None if validas is None else set(validas)
        return [(ts, a) for ts, a in self.avisos if ts >= desde_ts and (permitidas is None or a in permitidas)]

    def registrar_atividade(self, atividade: str, validas: Iterable[str]) -> int:
        if atividade not in set(validas):
            raise ValueError(f"atividade desconhecida: {str(atividade)[:40]!r}")
        ts = int(self._relogio())
        self.avisos.append((ts, atividade))
        return ts

    def ler_memoria(self) -> dict:
        return {k: dict(v) for k, v in self.memoria.items()}

    def gravar_memoria(self, tipo: str, item: dict) -> str:
        if tipo not in ("eventos", "professores", "aulas") or not isinstance(item, dict):
            raise ValueError("tipo de memória inválido")
        chave = f"demo{sum(len(v) for v in self.memoria.values()) + 1}"
        self.memoria.setdefault(tipo, {})[chave] = dict(item)
        return chave

    def registrar_conversa(self, registro: dict) -> None:
        self.conversas.append(dict(registro))


def criar_app_demo(responder=None, senha: Optional[str] = None):
    """O app de produção com o Firebase trocado pelo banco em memória."""
    senha = senha or os.environ.get("SENHA_ACESSO") or SENHA_DEMO
    return criar_app(senha=senha, firebase=FirebaseDemo(), responder=responder or ResponderPadrao())


app = criar_app_demo()


def perguntar(textos: Iterable[str], responder=None) -> List[dict]:
    """Faz as perguntas pela própria API (mesmo caminho do site) e devolve as respostas em JSON."""
    from fastapi.testclient import TestClient     # só aqui: precisa do httpx, que o servidor não usa

    senha = "x" * 8 + "-demo-cli"
    cliente = TestClient(criar_app_demo(responder=responder, senha=senha))
    saida = []
    for texto in textos:
        r = cliente.post("/perguntar", json={"texto": texto}, auth=("demo", senha))
        saida.append({"pergunta": texto, "http": r.status_code, **r.json()})
    return saida


def main(argv: Optional[List[str]] = None) -> int:
    textos = (argv if argv is not None else sys.argv[1:]) or ["oi aura, tudo bem?", "qual a temperatura do quarto?"]
    resultados = perguntar(textos)
    print(json.dumps(resultados, ensure_ascii=False, indent=2))
    return 0 if all(r["http"] == 200 for r in resultados) else 1


if __name__ == "__main__":
    raise SystemExit(main())
