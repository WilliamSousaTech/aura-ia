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


def leitura(agora, atras_s=20, temp=27.44, umid=52.0, ldr=100):
    return Leitura(ts=int(agora.timestamp()) - atras_s, temp_c=temp, umid_pct=umid, ldr=ldr)


def estado(rotina=None, lei="padrao", avisos=(), agora=None, cfg=CFG):
    agora = agora or em(0, 15, 30)
    rotina = rotina or montar(bloco("seg-sex", "14:00", "18:00", "faculdade"))
    lei = leitura(agora) if lei == "padrao" else lei
    return es.montar_estado(lei, rotina, avisos, agora, cfg)


# ======================================================================================
# Contrato do corpo de /estado
# ======================================================================================
def test_chaves_do_contrato():
    e = estado()
    assert set(e) == {"leitura", "contexto", "linha_do_dia", "atividades", "aviso"}
    assert {"ts", "temp_c", "umid_pct", "ldr", "ha_segundos", "luz_texto", "incerteza"} <= set(e["leitura"])
    assert set(e["contexto"]) == {"dia_semana", "hora_local", "periodo", "atividade", "origem", "proxima", "minutos_ate_proxima"}


def test_json_estrito_sem_nan():
    json.dumps(estado(), allow_nan=False)


def test_valores_da_leitura():
    agora = em(0, 15, 30)
    e = estado(agora=agora, lei=leitura(agora, atras_s=20, temp=27.44, umid=52.04, ldr=100))
    lei = e["leitura"]
    assert lei["temp_c"] == 27.4 and lei["umid_pct"] == 52.0 and lei["ldr"] == 100
    assert lei["ha_segundos"] == 20
    assert lei["ts"] == int(agora.timestamp()) - 20
    assert lei["luz_texto"] == "baixa"


def test_aviso_de_maturidade_e_incerteza():
    e = estado()
    assert "Protótipo" in e["aviso"] and "DHT11" in e["aviso"]
    assert e["leitura"]["incerteza"] == {"temp_c": 2.0, "umid_pct": 5.0}


def test_incerteza_devolvida_e_copia():
    e = estado()
    e["leitura"]["incerteza"]["temp_c"] = 99
    assert es.INCERTEZA_SENSOR["temp_c"] == 2.0
    assert estado()["leitura"]["incerteza"]["temp_c"] == 2.0


def test_atividades_do_estado_sao_os_botoes_padrao():
    assert estado()["atividades"] == list(es.ATIVIDADES_PADRAO)
    assert len(set(es.ATIVIDADES_PADRAO)) == len(es.ATIVIDADES_PADRAO)


def test_contexto_igual_ao_da_rotina():
    agora = em(0, 15, 30)
    r = montar(bloco("seg-sex", "14:00", "18:00", "faculdade"), bloco("seg-sex", "20:00", "22:00", "academia"))
    e = estado(rotina=r, agora=agora)
    assert e["contexto"] == ro.contexto_rotina(r, [], agora)
    assert e["contexto"]["atividade"] == "faculdade" and e["contexto"]["origem"] == "rotina"
    assert e["contexto"]["proxima"] == "academia" and e["contexto"]["minutos_ate_proxima"] == 270
    assert re.fullmatch(r"\d\d:\d\d", e["contexto"]["hora_local"])


def test_entrada_nao_e_alterada():
    cfg = json.loads(json.dumps(CFG))
    avisos = [(int(em(0, 15, 0).timestamp()), "estudo")]
    estado(cfg=cfg, avisos=avisos)
    assert cfg == CFG
    assert avisos == [(int(em(0, 15, 0).timestamp()), "estudo")]


# ======================================================================================
# Leitura ausente, incompleta ou estranha
# ======================================================================================
def test_sem_leitura_ainda():
    e = estado(lei=None)
    assert e["leitura"] is None
    assert e["contexto"]["atividade"] == "faculdade"
    assert e["linha_do_dia"] and e["atividades"]


@pytest.mark.parametrize("ruim", [None, math.nan, math.inf, -math.inf, True, "27", [1]])
def test_campo_invalido_vira_null(ruim):
    agora = em(0, 15, 30)
    lei = Leitura(ts=int(agora.timestamp()) - 5, temp_c=ruim, umid_pct=ruim, ldr=ruim)
    e = estado(lei=lei, agora=agora)
    assert e["leitura"]["temp_c"] is None
    assert e["leitura"]["umid_pct"] is None
    assert e["leitura"]["ldr"] is None
    assert e["leitura"]["luz_texto"] is None
    assert e["leitura"]["ha_segundos"] == 5
    json.dumps(e, allow_nan=False)


@pytest.mark.parametrize("ruim", [None, math.nan, True, "abc"])
def test_ts_invalido_nao_derruba(ruim):
    lei = Leitura(ts=ruim, temp_c=25.0, umid_pct=50.0, ldr=100)
    e = estado(lei=lei)
    assert e["leitura"]["ts"] is None and e["leitura"]["ha_segundos"] is None
    assert e["leitura"]["temp_c"] == 25.0
    json.dumps(e, allow_nan=False)


def test_so_um_campo_invalido_preserva_os_outros():
    agora = em(0, 15, 30)
    lei = Leitura(ts=int(agora.timestamp()), temp_c=math.nan, umid_pct=48.0, ldr=3000)
    e = estado(lei=lei, agora=agora)["leitura"]
    assert e["temp_c"] is None and e["umid_pct"] == 48.0 and e["ldr"] == 3000 and e["luz_texto"] == "alta"


# ======================================================================================
# Idade da leitura
# ======================================================================================
@pytest.mark.parametrize("atras,esperado", [(0, 0), (1, 1), (59, 59), (60, 60), (3600, 3600), (86400, 86400)])
def test_ha_segundos(atras, esperado):
    agora = em(0, 15, 30)
    assert estado(lei=leitura(agora, atras_s=atras), agora=agora)["leitura"]["ha_segundos"] == esperado


def test_relogio_do_esp32_adiantado_nao_da_idade_negativa():
    agora = em(0, 15, 30)
    assert estado(lei=leitura(agora, atras_s=-30), agora=agora)["leitura"]["ha_segundos"] == 0
    assert estado(lei=leitura(agora, atras_s=-86400), agora=agora)["leitura"]["ha_segundos"] == 0


def test_idade_trunca_fracao_de_segundo():
    agora = em(0, 15, 30, 0).replace(microsecond=900_000)
    lei = Leitura(ts=int(agora.timestamp()) - 10, temp_c=25.0, umid_pct=50.0, ldr=100)
    assert es.idade_s(lei.ts, agora) == 10


# ======================================================================================
# Texto da luz
# ======================================================================================
@pytest.mark.parametrize("ldr,esperado", [
    (0, "baixa"), (1199, "baixa"), (1200, "média"), (2799, "média"), (2800, "alta"), (4095, "alta"),
])
def test_luz_texto_nos_limites(ldr, esperado):
    agora = em(0, 15, 30)
    assert estado(lei=leitura(agora, ldr=ldr), agora=agora)["leitura"]["luz_texto"] == esperado


def test_luz_invertida():
    cfg = {**CFG, "luz": {"invertido": True, "limites": [1200, 2800]}}
    agora = em(0, 15, 30)
    # 4095 - 0 = 4095 -> alta; 4095 - 4095 = 0 -> baixa
    assert estado(lei=leitura(agora, ldr=0), agora=agora, cfg=cfg)["leitura"]["luz_texto"] == "alta"
    assert estado(lei=leitura(agora, ldr=4095), agora=agora, cfg=cfg)["leitura"]["luz_texto"] == "baixa"


@pytest.mark.parametrize("invertido", [False, True])
def test_categoria_luz_concorda_com_regras(invertido):
    """es.categoria_luz repete a regra de regras.categorias; este teste impede as duas de se separarem."""
    cfg = {**CFG, "luz": {"invertido": invertido, "limites": [1200, 2800]}}
    for ldr in range(0, 4096, 25):
        assert es.categoria_luz(ldr, cfg) == regras.categorias(20.0, 50.0, ldr, cfg)[2], ldr
