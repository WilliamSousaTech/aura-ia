"""Testes de ia/sequencia.py e ia/gerador_corpus.py (gramática, exemplos, divisão cronológica, relatos)."""
import copy
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from coleta import rotina as ro
from coleta.baixar_firebase import Leitura, escrever_csv
from ia import contexto as c
from ia import gerador_corpus as gc
from ia import sequencia as sq
from ia import texto as tx

RAIZ = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
ROTINA = ro.ler_rotina(str(RAIZ / "rotina.yaml"))
ATIVS = gc.atividades_do_modelo(ROTINA)
G = gc.carregar_gramatica(ATIVS)
T0 = int(datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc).timestamp())   # segunda 09:00 em Fortaleza


def leituras(horas=48, passo=60):
    import math
    out = []
    for i in range(horas * 3600 // passo):
        ts = T0 + i * passo
        out.append(Leitura(ts, 27 + 5 * math.sin(i / 200), 40 + 15 * math.sin(i / 90), int(2000 + 1500 * math.sin(i / 300))))
    return out


@pytest.fixture(scope="module")
def corpus():
    return gc.construir_corpus(leituras(), CFG, ROTINA, G, semente=7, n_treino=1500, n_validacao=300, n_teste=300,
                               n_cobertura=700)


# ------------------------------------------------------------------ sequencia
def test_sequencia_completa_formato():
    seq, ini = sq.sequencia_completa(("d_qua", "h10", "s_ok", "t_amena", "u_seca", "l_media"), ("oi",), "relato",
                                     "estudo", ("ok", "."))
    assert seq == ["<bos>", "d_qua", "h10", "s_ok", "t_amena", "u_seca", "l_media", "<usuario>", "oi", "<intencao>",
                   "i_relato", "<atividade>", "a_estudo", "<resposta>", "ok", ".", "<eos>"]
    assert seq[ini] == "i_relato" and seq[ini - 1] == "<intencao>"


def test_sequencia_longa_demais_e_recusada():
    with pytest.raises(ValueError):
        sq.sequencia_completa(("a",) * 6, (), "relato", "estudo", ("x",) * (sq.MAX_RESPOSTA + 1))


# ------------------------------------------------------------------ gramática
def test_gramatica_real_e_valida_e_cobre_todas_as_atividades():
    for slug in ATIVS:
        assert slug in G["resposta"]["esta"] and G["resposta"]["grupo"][slug] in G["resposta"]["fecho"]
