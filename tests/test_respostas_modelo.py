"""Testes de servidor/respostas_modelo.py: limiares, reserva por regras e carga preguiçosa do modelo."""
import json
import logging
from pathlib import Path

import numpy as np
import pytest
import yaml

from ia import contexto as c
from ia import texto as tx
from ia.vocab import construir_vocabulario
from servidor import respostas_modelo as rm
from servidor import respostas_regras as rr

RAIZ = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
VOCAB = construir_vocabulario(["estudo", "faculdade", "academia"], ["oi", "estou", "estudando", "agora", "como", "esta", "a", "umidade"],
                              ["a", "umidade", "está", "em", "cerca", "de", "<umid>", "por", "cento", ".", "entendi", ",",
                               "você", "estudando", "bons", "estudos", "!", "<temp>"])


class Falso:
    """'Modelo' de mentira: segue um roteiro de tokens (valor pode ser um token ou uma tupla de tokens empatados)."""

    def __init__(self, falas, quebra=False):
        self.falas, self.quebra = falas, quebra

    def notas(self, ids):
        if self.quebra:
            raise RuntimeError("falhou")
        n = np.full(len(VOCAB), -5.0)
        alvo = self.falas.get(len(ids))
        for t in ((alvo,) if isinstance(alvo, str) else (alvo or ())):
            n[VOCAB.id(t)] = 10.0
        return n


def roteiro(fala, intencao, atividade, palavras, eos=True):
    base = 9 + len(tx.tokens_usuario(fala))          # <bos> + 6 de contexto + <usuario> + fala + <intencao>
    f = {base: f"i_{intencao}", base + 2: atividade if isinstance(atividade, tuple) else f"a_{atividade}"}
    pos = base + 4
    for p in palavras:
        f[pos] = p
        pos += 1
    if eos:
        f[pos] = "<eos>"
    return f


def estado(sensor=True, hora="10:07"):
    leitura = {"ha_segundos": 20, "temp_c": 27.44, "umid_pct": 40.2, "ldr": 2000} if sensor else None
    return {"leitura": leitura, "contexto": {"dia_semana": "qua", "hora_local": hora}}
