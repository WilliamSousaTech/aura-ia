"""Testes do download Firebase -> CSV. Nenhum deles usa internet: o HTTP é simulado."""
import json

import pytest

from coleta import baixar_firebase as bf
from coleta.baixar_firebase import ErroFirebase, Leitura

TS0 = 1_795_471_468   # uma leitura real do ESP32, 23/11/2026


def reg(ts, temp=27.5, umid=50.0, ldr=100):
    """Um registro como o ESP32 grava em /leituras/<ts>."""
    return {"ts": ts, "temp_c": temp, "umid_pct": umid, "ldr": ldr}


def dados(*tss):
    return {str(ts): reg(ts) for ts in tss}


class HttpFalso:
    """Devolve respostas prontas, na ordem, e guarda o que foi pedido."""

    def __init__(self, *respostas):
        self.respostas = list(respostas)
        self.chamadas = []

    def __call__(self, metodo, url, corpo=None, cabecalhos=None):
        self.chamadas.append((metodo, url, corpo))
        status, conteudo = self.respostas.pop(0)
        return status, conteudo if isinstance(conteudo, str) else json.dumps(conteudo)
