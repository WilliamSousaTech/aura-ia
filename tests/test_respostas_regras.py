"""Testes de servidor/respostas_regras.py. Nenhum usa o relógio de verdade: cada teste escolhe o instante."""
import copy
import json
from datetime import datetime

import pytest

from coleta import regras
from coleta import rotina as ro
from coleta.baixar_firebase import Leitura
from coleta.rotina import carregar_rotina
from servidor import estado as es
from servidor import respostas_regras as rr

CFG = {
    "temperatura_c": {"limites": [26, 31]},
    "umidade_pct": {"limites": [30, 60]},
    "luz": {"invertido": False, "limites": [1200, 2800]},
}


def bloco(dias, ini, fim, atividade):
    return {"dias": dias, "inicio": ini, "fim": fim, "atividade": atividade}


ROTINA = carregar_rotina({"blocos": [bloco("seg-sex", "14:00", "18:00", "faculdade"),
                                     bloco("seg-sex", "20:00", "22:00", "academia")]})


def em(h, m=0):
    return datetime(2026, 11, 23, h, m, tzinfo=ro.FUSO_LOCAL)   # segunda-feira


def est(temp=27.4, umid=52.0, ldr=2000, atras=20, agora=None, rotina=ROTINA, avisos=(), leitura="padrao"):
    agora = agora or em(15, 30)
    lei = Leitura(int(agora.timestamp()) - atras, temp, umid, ldr) if leitura == "padrao" else leitura
    return es.montar_estado(lei, rotina, avisos, agora, CFG)
