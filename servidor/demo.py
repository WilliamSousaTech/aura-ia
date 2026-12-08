"""Modo demonstração: o servidor REAL com o modelo treinado REAL, sem precisar do Firebase.

Para quem avalia o projeto sem as credenciais do Firebase. O app é o mesmo `criar_app` da produção e as respostas
saem do Transformer em modelo/pesos.npz (inferência em NumPy). Só o Firebase é trocado por um banco em memória com
uma leitura de exemplo dos sensores (27,4 °C, 52 % de umidade, luz média). Nada é gravado em lugar nenhum: o que a
conversa "guardar" some quando o processo termina. O painel (/painel) mostra uma semana SINTÉTICA de leituras e
avisos, gerada por fórmula (sempre a mesma para o mesmo horário), só para a página ter o que desenhar.

Uso:
    uvicorn servidor.demo:app --port 8000                  # site em http://localhost:8000
    docker compose --profile demo up --build demo          # o mesmo, pelo Docker
    python -m servidor.demo "oi aura" "o que eu tenho agora?"   # perguntas pelo terminal, sem servidor

Senha da página: a variável SENHA_ACESSO, ou "demonstracao" se ela não estiver definida.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Iterable, List, Optional, Tuple

from coleta.baixar_firebase import Leitura
from servidor.app import criar_app
from servidor.respostas_modelo import ResponderPadrao

SENHA_DEMO = "demonstracao"
LEITURA_EXEMPLO = {"temp_c": 27.4, "umid_pct": 52.0, "ldr": 2000}
INTERVALO_DEMO_S = 120          # o ESP32 real manda uma leitura a cada ~2 min
FUSO_DEMO_H = -3
# Avisos de exemplo para o painel: (n-ésimo dia útil para trás, hora, minuto, atividade). O de 16:30 cai fora do
# horário da rotina de propósito, para a aderência não sair 100 %.
AVISOS_EXEMPLO = ((1, 14, 5, "faculdade"), (1, 20, 10, "academia"), (2, 20, 20, "academia"), (3, 8, 15, "trabalho"),
                  (3, 16, 30, "academia"), (4, 14, 0, "faculdade"), (4, 20, 5, "academia"))


def leitura_sintetica(ts: int) -> Leitura:
    """Uma leitura inventada, mas com o ritmo de um quarto real: mais quente à tarde, claro de dia, lâmpada à noite."""
    h = ((ts / 3600) + FUSO_DEMO_H) % 24
    ruido = math.sin(ts * 0.0137) * 0.4 + math.sin(ts * 0.0031) * 0.3
    temp = 26.5 + 3.0 * math.sin(2 * math.pi * (h - 9) / 24) + ruido
    umid = 54 - 9 * math.sin(2 * math.pi * (h - 9) / 24) + ruido * 3
    sol = max(0.0, math.sin(math.pi * (h - 6) / 12)) if 6 <= h <= 18 else 0.0
    lampada = 1500 if 19 <= h < 23.5 else 0
    ldr = int(min(4095, 120 + 2700 * sol + lampada + abs(ruido) * 150))
    return Leitura(ts=int(ts), temp_c=round(temp, 1), umid_pct=round(umid, 1), ldr=ldr)


def _avisos_exemplo(agora_ts: float) -> List[Tuple[int, str]]:
    from datetime import datetime, timedelta, timezone
    hoje = datetime.fromtimestamp(agora_ts, tz=timezone(timedelta(hours=FUSO_DEMO_H))).replace(
        hour=0, minute=0, second=0, microsecond=0)
    uteis, d = [], 1
    while len(uteis) < max(n for n, *_ in AVISOS_EXEMPLO):
        dia = hoje - timedelta(days=d)
        if dia.weekday() < 5:
            uteis.append(dia)
        d += 1
    return sorted((int(uteis[n - 1].replace(hour=h, minute=m).timestamp()), a) for n, h, m, a in AVISOS_EXEMPLO)


class FirebaseDemo:
    """Banco em memória com a mesma interface que o servidor usa do ClienteFirebase."""

    def __init__(self, relogio=time.time) -> None:
        self._relogio = relogio
        self.avisos: List[Tuple[int, str]] = _avisos_exemplo(relogio())   # todos com mais de 4 h: não mexem no /estado
        self.memoria: dict = {}
        self.conversas: List[dict] = []

    def ultima_leitura(self, quantas: int = 1) -> Optional[Leitura]:
        return Leitura(ts=int(self._relogio()) - 20, **LEITURA_EXEMPLO)    # uma leitura de 20 s atrás

    def leituras_desde(self, desde_ts: int, limite: int = 12_000) -> List[Leitura]:
        agora = int(self._relogio())
        primeiro = max(desde_ts, agora - limite * INTERVALO_DEMO_S)
        primeiro += (-primeiro) % INTERVALO_DEMO_S
        return [leitura_sintetica(ts) for ts in range(primeiro, agora + 1, INTERVALO_DEMO_S)]

    def avisos_recentes(self, desde_ts: int, validas: Optional[Iterable[str]] = None,
                        limite: int = 50) -> List[Tuple[int, str]]:
        permitidas = None if validas is None else set(validas)
        escolhidos = [(ts, a) for ts, a in self.avisos if ts >= desde_ts and (permitidas is None or a in permitidas)]
        return escolhidos[-limite:]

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
