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
