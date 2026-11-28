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


def montar(*blocos, validade=4):
    return carregar_rotina({"aviso_validade_h": validade, "blocos": list(blocos)})


@pytest.fixture
def aula():
    return montar(bloco("seg-sex", "13:00", "14:00", "se_arrumar"), bloco("seg-sex", "14:00", "18:00", "faculdade"))


# ---------- dias e horas ----------
def test_fuso_igual_ao_do_modulo_de_download():
    assert ro.FUSO_LOCAL.utcoffset(None) == bf.FUSO_LOCAL.utcoffset(None) == timedelta(hours=-3)


@pytest.mark.parametrize("entrada,esperado", [
    ("seg-sex", [0, 1, 2, 3, 4]),
    ("sab,dom", [5, 6]),
    (["seg", "qua-sex"], [0, 2, 3, 4]),
    ("sab-seg", [0, 5, 6]),          # dá a volta na semana
    ("SÁB", [5]),
    ("sex-sex", [4]),
    ("seg, seg", [0]),
])
def test_parse_dias_valido(entrada, esperado):
    assert ro.parse_dias(entrada) == esperado


@pytest.mark.parametrize("entrada", ["xyz", "", [], 5, ["seg", 3], "seg-xyz", "seg-ter-qua", None])
def test_parse_dias_invalido(entrada):
    with pytest.raises(ValueError):
        ro.parse_dias(entrada)


@pytest.mark.parametrize("texto,minutos", [("00:00", 0), ("8:05", 485), ("13:30", 810), ("23:59", 1439)])
def test_parse_hora_valida(texto, minutos):
    assert ro.parse_hora(texto) == minutos


def test_parse_hora_24_so_quando_permitido():
    assert ro.parse_hora("24:00", permitir_24=True) == 1440
    for ruim in ("24:00", "24:01", "25:00", "12:60", "1230", "", "ab:cd", "-1:00"):
        with pytest.raises(ValueError):
            ro.parse_hora(ruim, permitir_24=True if ruim == "24:01" else False)


@pytest.mark.parametrize("ruim", [810, 13.5, None, True])
def test_parse_hora_recusa_o_que_nao_e_texto_e_pede_aspas(ruim):
    with pytest.raises(ValueError, match="aspas"):
        ro.parse_hora(ruim)
