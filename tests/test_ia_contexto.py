"""Testes de ia/contexto.py: tokens do contexto, faixas, sensor sem leitura e marcadores."""
import math
from pathlib import Path

import pytest
import yaml

from ia import contexto as c
from servidor import respostas_regras as rr

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))


def test_constantes_iguais_as_do_servidor():
    assert c.LEITURA_VELHA_S == rr.LEITURA_VELHA_S
    assert c.LEITURA_MUITO_VELHA_S == rr.LEITURA_MUITO_VELHA_S


def test_quantidade_de_tokens_de_contexto_e_sem_repeticao():
    assert len(c.TOKENS_CONTEXTO) == 7 + 24 + 3 + 4 + 4 + 4
    assert len(set(c.TOKENS_CONTEXTO)) == len(c.TOKENS_CONTEXTO)


@pytest.mark.parametrize("idade, esperado", [
    (0, "s_ok"), (180, "s_ok"), (181, "s_velha"), (1800, "s_velha"), (1801, "s_nd"),
    (None, "s_nd"), (float("nan"), "s_nd"), (math.inf, "s_nd"), ("5", "s_nd"), (True, "s_nd"),
])
def test_estado_do_sensor(idade, esperado):
    assert c.estado_do_sensor(idade) == esperado


def test_construir_leitura_normal():
    x = c.construir(2, 10, 30, 29.44, 40.2, 2000, CFG)
    assert x.tokens == ("d_qua", "h10", "s_ok", "t_quente", "u_confortavel", "l_media")
    assert x.valores == {"<temp>": "29,4", "<umid>": "40,2"}
    assert (x.temp_cat, x.umid_cat, x.luz_cat) == ("quente", "confortavel", "media")


@pytest.mark.parametrize("temp, cat", [(25.99, "amena"), (26.0, "quente"), (30.99, "quente"), (31.0, "muito_quente")])
def test_limites_de_temperatura_do_config(temp, cat):
    assert c.construir(0, 0, 0, temp, 40, 2000, CFG).temp_cat == cat


@pytest.mark.parametrize("umid, cat", [(29.9, "seca"), (30.0, "confortavel"), (59.9, "confortavel"), (60.0, "umida")])
def test_limites_de_umidade_do_config(umid, cat):
    assert c.construir(0, 0, 0, 25, umid, 2000, CFG).umid_cat == cat


@pytest.mark.parametrize("ldr, cat", [(1199, "baixa"), (1200, "media"), (2799, "media"), (2800, "alta")])
def test_limites_de_luz_do_config(ldr, cat):
    assert c.construir(0, 0, 0, 25, 40, ldr, CFG).luz_cat == cat


def test_luz_invertida_usa_4095_menos_ldr():
    cfg = {**CFG, "luz": {**CFG["luz"], "invertido": True}}
    assert c.construir(0, 0, 0, 25, 40, 4000, cfg).luz_cat == "baixa"
    assert c.construir(0, 0, 0, 25, 40, 100, cfg).luz_cat == "alta"


def test_sem_leitura_tudo_vira_nd_e_nao_ha_valores():
    x = c.construir(6, 23, None, 30, 40, 2000, CFG)
    assert x.tokens == ("d_dom", "h23", "s_nd", "t_nd", "u_nd", "l_nd")
    assert x.valores == {}
    assert x.temp is None and x.umid is None
