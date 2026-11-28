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


def test_luz_texto_cobre_todas_as_categorias():
    assert set(es.LUZ_TEXTO) == set(regras.LUZ_NOMES)


def test_config_real_funciona():
    cfg = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
    agora = em(0, 15, 30)
    e = estado(lei=leitura(agora, ldr=100), agora=agora, cfg=cfg)
    assert e["leitura"]["luz_texto"] in set(es.LUZ_TEXTO.values())


# ======================================================================================
# Fuso horário
# ======================================================================================
def test_agora_sem_fuso_e_recusado():
    naive = datetime(2026, 11, 23, 15, 30)
    r = montar(bloco("seg-sex", "14:00", "18:00", "faculdade"))
    with pytest.raises(ValueError, match="fuso"):
        es.montar_estado(None, r, [], naive, CFG)
    with pytest.raises(ValueError, match="fuso"):
        es.montar_leitura(Leitura(1, 25.0, 50.0, 100), naive, CFG)
    with pytest.raises(ValueError, match="fuso"):
        es.linha_do_dia(r, naive)


@pytest.mark.parametrize("ruim", [None, "2026-11-23T15:30", 1795500000])
def test_agora_que_nao_e_datetime(ruim):
    with pytest.raises(ValueError, match="fuso"):
        es.linha_do_dia(montar(bloco("seg", "08:00", "09:00", "trabalho")), ruim)


def test_sem_leitura_ainda_exige_fuso():
    with pytest.raises(ValueError, match="fuso"):
        es.montar_estado(None, montar(bloco("seg", "08:00", "09:00", "trabalho")), [], datetime(2026, 11, 23), CFG)


def test_agora_em_utc_usa_o_dia_local():
    """Segunda 02:30 UTC ainda é domingo 23:30 em Fortaleza: vale a rotina do domingo."""
    r = montar(bloco("dom", "22:00", "24:00", "descanso"), bloco("seg", "00:00", "05:00", "dormir"))
    utc = datetime(2026, 11, 23, 2, 30, tzinfo=timezone.utc)
    e = es.montar_estado(None, r, [], utc, CFG)
    assert e["contexto"]["dia_semana"] == "dom" and e["contexto"]["hora_local"] == "23:30"
    assert e["contexto"]["atividade"] == "descanso"
    assert e["linha_do_dia"] == [{"inicio": "22:00", "fim": "24:00", "atividade": "descanso"}]


def test_idade_independe_do_fuso_de_agora():
    local = em(0, 15, 30)
    utc = local.astimezone(timezone.utc)
    lei = leitura(local, atras_s=90)
    assert es.montar_leitura(lei, local, CFG)["ha_segundos"] == es.montar_leitura(lei, utc, CFG)["ha_segundos"] == 90


# ======================================================================================
# Linha do dia
# ======================================================================================
def test_linha_do_dia_formato_e_ordem():
    r = montar(
        bloco("seg", "20:00", "22:00", "academia"),
        bloco("seg", "08:00", "11:00", "trabalho"),     # fora de ordem de propósito
        bloco("seg", "22:00", "24:00", "dormir"),
    )
    assert es.linha_do_dia(r, em(0, 12)) == [
        {"inicio": "08:00", "fim": "11:00", "atividade": "trabalho"},
        {"inicio": "20:00", "fim": "22:00", "atividade": "academia"},
        {"inicio": "22:00", "fim": "24:00", "atividade": "dormir"},
    ]


def test_meia_noite_vira_24_00():
    r = montar(bloco("seg", "22:00", "24:00", "dormir"))
    assert es.linha_do_dia(r, em(0))[0]["fim"] == "24:00"
    assert es._hhmm(0) == "00:00" and es._hhmm(1440) == "24:00" and es._hhmm(605) == "10:05"


def test_dia_sem_blocos_da_lista_vazia():
    r = montar(bloco("seg-sex", "08:00", "11:00", "trabalho"))
    assert es.linha_do_dia(r, em(6, 12)) == []            # domingo
    e = es.montar_estado(None, r, [], em(6, 12), CFG)
    assert e["linha_do_dia"] == [] and e["contexto"]["atividade"] == "livre" and e["contexto"]["origem"] == "livre"


def test_so_blocos_do_dia_pedido():
    r = montar(bloco("seg", "08:00", "09:00", "trabalho"), bloco("ter", "10:00", "11:00", "estudo"))
    assert [b["atividade"] for b in es.linha_do_dia(r, em(0, 12))] == ["trabalho"]
    assert [b["atividade"] for b in es.linha_do_dia(r, em(1, 12))] == ["estudo"]


def test_bloco_que_atravessa_a_meia_noite_aparece_nos_dois_dias():
    r = montar(bloco("seg", "22:00", "05:00", "dormir"))
    assert es.linha_do_dia(r, em(0, 12)) == [{"inicio": "22:00", "fim": "24:00", "atividade": "dormir"}]
    assert es.linha_do_dia(r, em(1, 12)) == [{"inicio": "00:00", "fim": "05:00", "atividade": "dormir"}]


def test_junta_blocos_colados_da_mesma_atividade():
    r = montar(bloco("seg", "08:00", "10:00", "trabalho"), bloco("seg", "10:00", "11:00", "trabalho"))
    assert es.linha_do_dia(r, em(0, 9)) == [{"inicio": "08:00", "fim": "11:00", "atividade": "trabalho"}]


def test_nao_junta_atividades_diferentes_nem_blocos_separados():
    r = montar(
        bloco("seg", "08:00", "10:00", "trabalho"),
        bloco("seg", "10:00", "11:00", "estudo"),         # colado, mas outra atividade
        bloco("seg", "12:00", "13:00", "estudo"),         # mesma atividade, mas com intervalo
    )
    assert es.linha_do_dia(r, em(0, 9)) == [
        {"inicio": "08:00", "fim": "10:00", "atividade": "trabalho"},
        {"inicio": "10:00", "fim": "11:00", "atividade": "estudo"},
        {"inicio": "12:00", "fim": "13:00", "atividade": "estudo"},
    ]


def test_ordena_mesmo_com_rotina_montada_fora_de_ordem():
    """carregar_rotina já ordena, mas linha_do_dia não pode depender disso (Rotina é um dataclass livre)."""
    r = ro.Rotina(blocos=(
        ro.Bloco(0, 20 * 60, 22 * 60, "academia"),
        ro.Bloco(0, 10 * 60, 11 * 60, "trabalho"),     # colado no seguinte, mas listado depois
        ro.Bloco(0, 8 * 60, 10 * 60, "trabalho"),
    ))
    assert es.linha_do_dia(r, em(0, 9)) == [
        {"inicio": "08:00", "fim": "11:00", "atividade": "trabalho"},
        {"inicio": "20:00", "fim": "22:00", "atividade": "academia"},
    ]


def test_junta_tres_blocos_em_cadeia():
    r = montar(bloco("seg", "08:00", "09:00", "estudo"), bloco("seg", "09:00", "10:00", "estudo"),
               bloco("seg", "10:00", "11:00", "estudo"))
    assert es.linha_do_dia(r, em(0, 9)) == [{"inicio": "08:00", "fim": "11:00", "atividade": "estudo"}]


def test_a_rotina_nao_e_alterada_pela_linha_do_dia():
    r = montar(bloco("seg", "08:00", "10:00", "trabalho"), bloco("seg", "10:00", "11:00", "trabalho"))
    antes = r.blocos
    es.linha_do_dia(r, em(0, 9))
    assert r.blocos == antes and len(r.blocos) == 2


@pytest.mark.parametrize("dia", range(7))
def test_rotina_real_gera_linha_valida_em_todos_os_dias(dia):
    """Vale mesmo depois que você editar o rotina.yaml: formato, ordem e ausência de sobreposição."""
    r = ro.ler_rotina(str(RAIZ / "rotina.yaml"))
    agora = em(dia, 12)
    e = es.montar_estado(None, r, [], agora, CFG)
    faixas = e["linha_do_dia"]
    fim_anterior = 0
    for f in faixas:
        assert re.fullmatch(r"\d\d:\d\d", f["inicio"]) and re.fullmatch(r"\d\d:\d\d", f["fim"])
        ini, fim = ro.parse_hora(f["inicio"]), ro.parse_hora(f["fim"], permitir_24=True)
        assert 0 <= ini < fim <= 1440
        assert ini >= fim_anterior
        fim_anterior = fim
        assert f["atividade"] in es.atividades_validas(r)
    json.dumps(e, allow_nan=False)


# ======================================================================================
# Avisos
# ======================================================================================
def test_aviso_recente_vence_a_rotina():
    agora = em(0, 15, 30)
    avisos = [(int(em(0, 15, 20).timestamp()), "estudo")]
    c = estado(agora=agora, avisos=avisos)["contexto"]
    assert c["atividade"] == "estudo" and c["origem"] == "aviso"


def test_aviso_no_futuro_e_ignorado():
    agora = em(0, 15, 30)
    avisos = [(int(agora.timestamp()) + 600, "estudo")]
    c = estado(agora=agora, avisos=avisos)["contexto"]
    assert c["atividade"] == "faculdade" and c["origem"] == "rotina"


def test_aviso_antigo_expira():
    agora = em(0, 15, 30)
    avisos = [(int(em(0, 10, 0).timestamp()), "estudo")]        # 5 h30 atrás, validade padrão 4 h
    c = estado(agora=agora, avisos=avisos)["contexto"]
    assert c["origem"] == "rotina"


def test_avisos_aceita_gerador():
    agora = em(0, 15, 30)
    c = estado(agora=agora, avisos=((int(em(0, 15, 20).timestamp()), "estudo") for _ in range(1)))["contexto"]
    assert c["atividade"] == "estudo"


# ======================================================================================
# Atividades válidas
# ======================================================================================
def test_atividades_validas_juntam_padrao_e_rotina():
    r = montar(bloco("seg", "13:00", "14:00", "se_arrumar"), bloco("seg", "14:00", "18:00", "faculdade"),
               bloco("ter", "13:00", "14:00", "se_arrumar"))
    v = es.atividades_validas(r)
    assert v[: len(es.ATIVIDADES_PADRAO)] == es.ATIVIDADES_PADRAO
    assert v[-1] == "se_arrumar" and v.count("se_arrumar") == 1 and v.count("faculdade") == 1
    assert len(v) == len(es.ATIVIDADES_PADRAO) + 1


def test_atividades_validas_sem_blocos_extras():
    r = montar(bloco("seg", "14:00", "18:00", "faculdade"))
    assert es.atividades_validas(r) == es.ATIVIDADES_PADRAO


def test_livre_nao_e_atividade_de_aviso():
    assert "livre" not in es.atividades_validas(montar(bloco("seg", "14:00", "18:00", "faculdade")))


# ======================================================================================
# Reforços (mutação automática): números do aviso, fuso sem deslocamento, inversão da luz, arredondamento, relógio
# ======================================================================================
def test_aviso_cita_os_mesmos_numeros_da_incerteza():
    assert f"{es.INCERTEZA_SENSOR['temp_c']:g} °C" in es.AVISO_MATURIDADE
    assert f"{es.INCERTEZA_SENSOR['umid_pct']:g} %" in es.AVISO_MATURIDADE


def test_fuso_que_nao_informa_deslocamento_e_recusado():
    class SemDeslocamento(tzinfo):                        # tzinfo presente, mas utcoffset() devolve None
        def utcoffset(self, dt):
            return None

        def dst(self, dt):
            return None

        def tzname(self, dt):
            return "?"
    ingenuo_de_fato = datetime(2026, 11, 23, 15, 30, tzinfo=SemDeslocamento())
    assert ingenuo_de_fato.tzinfo is not None and ingenuo_de_fato.utcoffset() is None
    with pytest.raises(ValueError, match="fuso"):
        es.linha_do_dia(montar(bloco("seg", "08:00", "09:00", "trabalho")), ingenuo_de_fato)


@pytest.mark.parametrize("ldr,esperado", [
    (2896, "baixa"), (2895, "média"),       # luz invertida = 4095 - ldr: 1199 é baixa, 1200 já é média
    (1296, "média"), (1295, "alta"),        # 2799 é média, 2800 já é alta
])
def test_luz_invertida_nos_limites(ldr, esperado):
    cfg = {**CFG, "luz": {"invertido": True, "limites": [1200, 2800]}}
    agora = em(0, 15, 30)
    assert estado(lei=leitura(agora, ldr=ldr), agora=agora, cfg=cfg)["leitura"]["luz_texto"] == esperado


def test_arredondamento_de_uma_casa():
    agora = em(0, 15, 30)
    lei = estado(agora=agora, lei=leitura(agora, temp=27.46, umid=52.37))["leitura"]
    assert lei["temp_c"] == 27.5 and lei["umid_pct"] == 52.4


@pytest.mark.parametrize("minutos,texto", [(0, "00:00"), (59, "00:59"), (18 * 60 + 45, "18:45"), (23 * 60 + 59, "23:59"),
                                           (9 * 60 + 5, "09:05"), (1440, "24:00")])
def test_hhmm(minutos, texto):
    assert es._hhmm(minutos) == texto


def test_linha_do_dia_com_minutos_altos():
    r = montar(bloco("seg", "18:45", "19:50", "estudo"))
    assert es.linha_do_dia(r, em(0, 12)) == [{"inicio": "18:45", "fim": "19:50", "atividade": "estudo"}]


def test_junta_so_com_o_ultimo_bloco_ja_guardado():
    r = montar(bloco("seg", "08:00", "09:00", "trabalho"), bloco("seg", "09:00", "10:00", "estudo"),
               bloco("seg", "10:00", "11:00", "estudo"))
    assert es.linha_do_dia(r, em(0, 9)) == [
        {"inicio": "08:00", "fim": "09:00", "atividade": "trabalho"},
        {"inicio": "09:00", "fim": "11:00", "atividade": "estudo"},
    ]
