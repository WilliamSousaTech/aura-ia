"""Testes de servidor/estado.py. Nenhum usa o relógio de verdade: cada teste escolhe o instante."""
import json
import math
import re
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path

import pytest
import yaml

from coleta import regras
from coleta import rotina as ro
from coleta.baixar_firebase import Leitura
from coleta.rotina import carregar_rotina
from servidor import estado as es

RAIZ = Path(__file__).resolve().parents[1]
CFG = {
    "temperatura_c": {"limites": [26, 31]},
    "umidade_pct": {"limites": [30, 60]},
    "luz": {"invertido": False, "limites": [1200, 2800]},
}
SEG = datetime(2026, 11, 23, tzinfo=ro.FUSO_LOCAL)   # segunda-feira, 00:00 local


def em(dias=0, h=0, m=0, s=0):
    """Instante local COM fuso, `dias` depois da segunda-feira 23/11/2026."""
    return (SEG + timedelta(days=dias)).replace(hour=h, minute=m, second=s)


def bloco(dias, ini, fim, atividade):
    return {"dias": dias, "inicio": ini, "fim": fim, "atividade": atividade}


def montar(*blocos, validade=4):
    return carregar_rotina({"aviso_validade_h": validade, "blocos": list(blocos)})
