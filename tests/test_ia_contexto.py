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
    assert len(c.TOKENS_CONTEXTO) == 7 + 24 + 4 + 1 + 3 + 4 + 4 + 4
    assert len(set(c.TOKENS_CONTEXTO)) == len(c.TOKENS_CONTEXTO)


@pytest.mark.parametrize("idade, esperado", [
    (0, "s_ok"), (180, "s_ok"), (181, "s_velha"), (1800, "s_velha"), (1801, "s_nd"),
    (None, "s_nd"), (float("nan"), "s_nd"), (math.inf, "s_nd"), ("5", "s_nd"), (True, "s_nd"),
])
def test_estado_do_sensor(idade, esperado):
    assert c.estado_do_sensor(idade) == esperado


def test_construir_leitura_normal():
    x = c.construir(2, 10, 30, 29.44, 40.2, 2000, CFG)
    assert x.tokens == ("d_qua", "h10", "p_manha", "r_nenhum", "s_ok", "t_quente", "u_confortavel", "l_media")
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
    assert x.tokens == ("d_dom", "h23", "p_noite", "r_nenhum", "s_nd", "t_nd", "u_nd", "l_nd")
    assert x.valores == {}
    assert x.temp is None and x.umid is None


def test_leitura_muito_velha_e_tratada_como_sem_leitura():
    x = c.construir(1, 5, 5000, 30, 40, 2000, CFG)
    assert x.sensor == "s_nd" and x.valores == {}


def test_leitura_velha_mantem_numeros_mas_marca_s_velha():
    x = c.construir(1, 5, 600, 30, 40, 2000, CFG)
    assert x.sensor == "s_velha" and "<temp>" in x.valores


def test_sensor_com_falha_parcial_so_zera_a_variavel():
    x = c.construir(1, 5, 10, None, 40, float("nan"), CFG)
    assert x.tokens[5:] == ("t_nd", "u_confortavel", "l_nd")
    assert x.valores == {"<umid>": "40,0"}


@pytest.mark.parametrize("dia", [-1, 7, 1.0, "seg", None, True])
def test_dia_invalido(dia):
    with pytest.raises(ValueError):
        c.construir(dia, 10, 0, 25, 40, 2000, CFG)


@pytest.mark.parametrize("hora", [-1, 24, 1.5, "10", None, False])
def test_hora_invalida(hora):
    with pytest.raises(ValueError):
        c.construir(0, hora, 0, 25, 40, 2000, CFG)


def test_contexto_de_leitura_converte_utc_para_utc_menos_3():
    # 2026-11-25 13:00 UTC = 10:00 em Fortaleza, uma quarta-feira.
    from datetime import datetime, timezone
    ts = int(datetime(2026, 11, 25, 13, 0, tzinfo=timezone.utc).timestamp())
    x = c.contexto_de_leitura(ts, 25, 40, 2000, CFG)
    assert x.tokens[:2] == ("d_qua", "h10")


def test_contexto_de_leitura_na_virada_do_dia():
    from datetime import datetime, timezone
    ts = int(datetime(2026, 11, 26, 2, 30, tzinfo=timezone.utc).timestamp())   # 23:30 de quarta, em Fortaleza
    assert c.contexto_de_leitura(ts, 25, 40, 2000, CFG).tokens[:2] == ("d_qua", "h23")


def _estado(leitura, dia="qua", hora="10:07"):
    return {"leitura": leitura, "contexto": {"dia_semana": dia, "hora_local": hora}}


def test_contexto_de_estado_com_leitura():
    est = _estado({"ha_segundos": 20, "temp_c": 24.0, "umid_pct": 28.0, "ldr": 3000})
    x = c.contexto_de_estado(est, CFG)
    assert x.tokens == ("d_qua", "h10", "p_manha", "r_nenhum", "s_ok", "t_amena", "u_seca", "l_alta")


def test_contexto_de_estado_sem_leitura():
    assert c.contexto_de_estado(_estado(None), CFG).sensor == "s_nd"


@pytest.mark.parametrize("estado", [None, {}, {"contexto": None}, _estado(None, dia="xxx"), _estado(None, hora="abc"),
                                    _estado(None, hora=None), "texto", 5])
def test_contexto_de_estado_invalido(estado):
    with pytest.raises(ValueError):
        c.contexto_de_estado(estado, CFG)


def test_tokens_de_intencao_e_atividade():
    assert c.token_intencao("umidade") == "i_umidade"
    with pytest.raises(ValueError):
        c.token_intencao("xyz")
    assert c.token_atividade("faculdade") == "a_faculdade"
    assert c.slug_da_atividade("a_faculdade") == "faculdade"
    with pytest.raises(ValueError):
        c.slug_da_atividade("faculdade")


@pytest.mark.parametrize("v, texto", [(29.44, "29,4"), (40.0, "40,0"), (0.05, "0,1"), (-3.2, "-3,2")])
def test_formatar_valor(v, texto):
    assert c.formatar_valor(v) == texto


@pytest.mark.parametrize("hora, periodo", [(0, "madrugada"), (5, "madrugada"), (6, "manha"), (11, "manha"),
                                            (12, "tarde"), (17, "tarde"), (18, "noite"), (23, "noite")])
def test_periodo_do_dia(hora, periodo):
    assert c.periodo_de_hora(hora) == periodo
    assert c.construir(0, hora, None, None, None, None, CFG).tokens[2] == f"p_{periodo}"


@pytest.mark.parametrize("minutos, texto", [(0, "0 min"), (45, "45 min"), (60, "1 h"), (113, "1 h 53 min"),
                                             (120, "2 h"), (-5, "0 min")])
def test_formatar_minutos(minutos, texto):
    assert c.formatar_minutos(minutos) == texto


def test_aviso_e_proxima_atividade_entram_no_contexto():
    x = c.construir(3, 18, 10, 36.9, 27.0, 300, CFG, aviso="compromisso", prox="academia", prox_min=113)
    assert x.tokens[3] == "r_compromisso" and x.aviso == "compromisso"
    assert x.valores["<prox>"] == "academia" and x.valores["<tempo>"] == "1 h 53 min"


def test_contexto_de_estado_respeita_aviso_e_proxima():
    estado = {"leitura": {"ha_segundos": 40, "temp_c": 36.9, "umid_pct": 27, "ldr": 300},
              "contexto": {"dia_semana": "qui", "hora_local": "18:07", "atividade": "compromisso", "origem": "aviso",
                           "proxima": "academia", "minutos_ate_proxima": 113}}
    x = c.contexto_de_estado(estado, CFG)
    assert x.tokens[:4] == ("d_qui", "h18", "p_noite", "r_compromisso")
    assert x.valores["<prox>"] == "academia" and x.valores["<tempo>"] == "1 h 53 min"
    estado["contexto"]["origem"] = "rotina"
    assert c.contexto_de_estado(estado, CFG).tokens[3] == "r_nenhum"
