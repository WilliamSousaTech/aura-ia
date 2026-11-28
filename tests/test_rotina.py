"""Testes da rotina. Nenhum usa o relógio de verdade: cada teste escolhe o instante."""
from datetime import datetime, timedelta, timezone

import pytest
import yaml

from coleta import baixar_firebase as bf
from coleta import rotina as ro
from coleta.rotina import carregar_rotina

SEG = datetime(2026, 11, 23)   # segunda-feira, hora local


def em(dias, h=0, m=0, s=0):
    """Instante local (sem fuso) a `dias` da segunda-feira 23/11/2026."""
    return (SEG + timedelta(days=dias)).replace(hour=h, minute=m, second=s)


def ts(dt):
    """ts em UTC de um instante local (sem fuso)."""
    return int(dt.replace(tzinfo=ro.FUSO_LOCAL).timestamp())


def bloco(dias, ini, fim, atividade):
    return {"dias": dias, "inicio": ini, "fim": fim, "atividade": atividade}
