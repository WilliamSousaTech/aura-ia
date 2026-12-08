"""Testes de servidor/painel.py (lógica pura) e das rotas /painel e /painel/dados."""
import json
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from coleta import rotina as ro
from coleta.baixar_firebase import Leitura
from servidor import painel as pn
from servidor.app import criar_app
from servidor.demo import FirebaseDemo, criar_app_demo, leitura_sintetica

FUSO = ro.FUSO_LOCAL
AGORA = datetime(2026, 12, 7, 15, 30, tzinfo=FUSO)          # segunda-feira, 15h30
ROTINA = ro.carregar_rotina({"blocos": [
    {"dias": "seg-sex", "inicio": "14:00", "fim": "18:00", "atividade": "faculdade"},
    {"dias": "seg-dom", "inicio": "00:00", "fim": "06:00", "atividade": "dormir"},
]})
SENHA = "senha-de-teste-123"


def ts(d: datetime) -> int:
    return int(d.timestamp())


def lt(d: datetime, temp=25.0, umid=50.0, ldr=1000) -> Leitura:
    return Leitura(ts=ts(d), temp_c=temp, umid_pct=umid, ldr=ldr)


# ======================================================================================
# janela
# ======================================================================================
def test_janela_em_horas_cheias_e_inclui_a_hora_atual():
    inicio, fim = pn.janela(AGORA)
    assert fim == datetime(2026, 12, 7, 16, 0, tzinfo=FUSO)
    assert fim - inicio == timedelta(days=7)


def test_janela_converte_outro_fuso():
    from datetime import timezone
    assert pn.janela(AGORA.astimezone(timezone.utc)) == pn.janela(AGORA)


@pytest.mark.parametrize("dias", [0, 32, True, 1.5])
def test_janela_recusa_dias_ruins(dias):
    with pytest.raises(ValueError):
        pn.janela(AGORA, dias)


def test_janela_exige_fuso():
    with pytest.raises(ValueError):
        pn.janela(datetime(2026, 12, 7, 15, 30))


# ======================================================================================
# montar_painel
# ======================================================================================
def test_sem_dados_nada_e_inventado():
    p = pn.montar_painel([], [], ROTINA, AGORA)
    assert len(p["serie"]) == 168 and all(h["n"] == 0 and h["temp"] is None and h["luz"] is None for h in p["serie"])
    assert p["resumo"]["leituras"] == 0 and p["resumo"]["cobertura_pct"] == 0.0
    assert p["resumo"]["temp"] is None and p["resumo"]["ultima_ts"] is None
    assert all(v is None for linha in p["mapa_luz"]["valores"] for v in linha)
    assert p["aderencia"] == {"avisos": 0, "no_horario": 0, "pct": None}
    assert p["aviso"] == pn.AVISO_INCERTEZA


def test_media_por_hora_e_buraco_fica_none():
    h = datetime(2026, 12, 7, 14, 0, tzinfo=FUSO)
    leituras = [lt(h + timedelta(minutes=5), 24.0, 40.0, 1000), lt(h + timedelta(minutes=50), 26.0, 60.0, 3000)]
    p = pn.montar_painel(leituras, [], ROTINA, AGORA)
    ultima, penultima, antes = p["serie"][-1], p["serie"][-2], p["serie"][-3]
    assert penultima["ts"] == ts(h) and penultima["n"] == 2
    assert (penultima["temp"], penultima["umid"], penultima["luz"]) == (25.0, 50.0, 2000)
    assert ultima["n"] == 0 and ultima["temp"] is None and antes["temp"] is None
    assert p["resumo"]["temp"] == {"min": 24.0, "media": 25.0, "max": 26.0}
    assert p["resumo"]["horas_com_dado"] == 1 and p["resumo"]["cobertura_pct"] == round(100 / 168, 1)


def test_leituras_fora_da_janela_sao_ignoradas():
    inicio, fim = pn.janela(AGORA)
    leituras = [lt(inicio - timedelta(seconds=1)), lt(fim), lt(inicio)]
    p = pn.montar_painel(leituras, [], ROTINA, AGORA)
    assert p["resumo"]["leituras"] == 1 and p["serie"][0]["n"] == 1


def test_mapa_de_luz_por_dia_da_semana_e_hora():
    seg_15h = datetime(2026, 12, 7, 15, 10, tzinfo=FUSO)
    dom_3h = datetime(2026, 12, 6, 3, 0, tzinfo=FUSO)
    p = pn.montar_painel([lt(seg_15h, ldr=3000), lt(dom_3h, ldr=100)], [], ROTINA, AGORA)
    assert p["mapa_luz"]["dias"][0] == "seg"
    assert p["mapa_luz"]["valores"][0][15] == 3000 and p["mapa_luz"]["valores"][6][3] == 100
    assert p["mapa_luz"]["valores"][0][14] is None


def test_horas_planejadas_e_clima_por_atividade():
    leituras = [lt(datetime(2026, 12, 7, 15, 0, tzinfo=FUSO), temp=30.0), lt(datetime(2026, 12, 7, 3, 0, tzinfo=FUSO), temp=22.0),
                lt(datetime(2026, 12, 7, 10, 0, tzinfo=FUSO), temp=26.0)]
    p = pn.montar_painel(leituras, [], ROTINA, AGORA)
    por = {a["atividade"]: a for a in p["atividades"]}
    # janela: seg 30/11 16h até seg 7/12 16h
    # faculdade = seg 30/11 16–18h (2) + ter a sex (4 x 4) + seg 7/12 14–16h (2)
    assert por["faculdade"]["horas_planejadas"] == 2 + 4 * 4 + 2
    assert por["dormir"]["horas_planejadas"] == 7 * 6     # madrugadas de ter 1/12 a seg 7/12
    assert por["livre"]["horas_planejadas"] == 168 - 20 - 42
    assert sum(a["horas_planejadas"] for a in p["atividades"]) == 168
    assert por["faculdade"]["temp_media"] == 30.0 and por["dormir"]["temp_media"] == 22.0 and por["livre"]["temp_media"] == 26.0
    assert p["atividades"][0]["atividade"] == "livre"   # ordenado por horas planejadas


def test_aderencia_conta_so_avisos_no_horario_da_rotina():
    avisos = [(ts(datetime(2026, 12, 7, 14, 5, tzinfo=FUSO)), "faculdade"),   # no horário
              (ts(datetime(2026, 12, 6, 14, 5, tzinfo=FUSO)), "faculdade"),   # domingo: fora
              (ts(datetime(2026, 12, 5, 20, 0, tzinfo=FUSO)), "academia"),    # não está na rotina
              (ts(datetime(2026, 11, 20, 14, 5, tzinfo=FUSO)), "faculdade")]  # fora da janela
    p = pn.montar_painel([], avisos, ROTINA, AGORA)
    assert p["aderencia"] == {"avisos": 3, "no_horario": 1, "pct": 33.3}
    por = {a["atividade"]: a for a in p["atividades"]}
    assert (por["faculdade"]["avisos"], por["faculdade"]["avisos_no_horario"]) == (2, 1)
    assert por["academia"]["horas_planejadas"] == 0 and por["academia"]["avisos"] == 1


def test_resultado_e_json_puro():
    leituras = [leitura_sintetica(t) for t in range(ts(AGORA) - 7 * 86400, ts(AGORA), 120)]
    p = pn.montar_painel(leituras, [], ROTINA, AGORA)
    assert json.loads(json.dumps(p)) == p
    assert p["resumo"]["cobertura_pct"] == 100.0


# ======================================================================================
# Rotas
# ======================================================================================
class FirebaseContador(FirebaseDemo):
    def __init__(self, relogio):
        super().__init__(relogio)
        self.pedidos = 0

    def leituras_desde(self, desde_ts, limite=12_000):
        self.pedidos += 1
        return super().leituras_desde(desde_ts, limite)


def app_teste(tmp_path=None, fb=None):
    return criar_app(senha=SENHA, firebase=fb or FirebaseContador(lambda: AGORA.timestamp()), rotina=ROTINA,
                     cfg={}, relogio=lambda: AGORA, **({"pasta_web": tmp_path} if tmp_path else {}))


def test_painel_dados_exige_senha():
    c = TestClient(app_teste())
    assert c.get("/painel/dados").status_code == 401
    assert c.get("/painel").status_code == 401
    assert c.get("/painel/dados", auth=("x", "errada-123")).status_code == 401


def test_painel_dados_ok_e_cacheado():
    fb = FirebaseContador(lambda: AGORA.timestamp())
    c = TestClient(app_teste(fb=fb))
    r1 = c.get("/painel/dados", auth=("x", SENHA))
    r2 = c.get("/painel/dados", auth=("x", SENHA))
    assert r1.status_code == 200 and r1.json() == r2.json()
    assert r1.headers["cache-control"] == "no-store"
    assert fb.pedidos == 1                       # a segunda veio do cache de 2 min
    assert len(r1.json()["serie"]) == 168 and r1.json()["resumo"]["leituras"] > 5000


def test_painel_firebase_fora_do_ar_vira_503(monkeypatch):
    from coleta.baixar_firebase import ErroFirebase
    fb = FirebaseContador(lambda: AGORA.timestamp())

    def falha(*a, **k):
        raise ErroFirebase("HTTP 500 (segredo)")
    monkeypatch.setattr(fb, "leituras_desde", falha)
    r = TestClient(app_teste(fb=fb)).get("/painel/dados", auth=("x", SENHA))
    assert r.status_code == 503 and "segredo" not in r.text


def test_pagina_do_painel_servida_com_csp():
    r = TestClient(app_teste()).get("/painel", auth=("x", SENHA))
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "default-src 'none'" in r.headers["content-security-policy"]
    assert b"/painel/dados" in r.content


def test_pagina_do_painel_faltando_vira_503(tmp_path):
    (tmp_path / "index.html").write_text("<p>oi</p>")
    r = TestClient(app_teste(tmp_path)).get("/painel", auth=("x", SENHA))
    assert r.status_code == 503


def test_pagina_principal_tem_link_para_o_painel():
    r = TestClient(app_teste()).get("/", auth=("x", SENHA))
    assert b'href="/painel"' in r.content


# ======================================================================================
# Demo
# ======================================================================================
def test_demo_tem_semana_sintetica_e_avisos_antigos():
    fb = FirebaseDemo(lambda: AGORA.timestamp())
    assert all(t < ts(AGORA) - 4 * 3600 for t, _ in fb.avisos)        # não mexem no /estado
    assert fb.avisos_recentes(ts(AGORA) - 4 * 3600) == []
    semana = fb.leituras_desde(ts(AGORA) - 7 * 86400)
    assert 5000 <= len(semana) <= 5041 and semana == sorted(semana, key=lambda x: x.ts)
    assert all(15 < x.temp_c < 35 and 0 <= x.ldr <= 4095 for x in semana)
    assert leitura_sintetica(T := ts(AGORA)) == leitura_sintetica(T)  # determinística


def test_demo_painel_pela_api():
    c = TestClient(criar_app_demo(senha=SENHA))
    d = c.get("/painel/dados", auth=("x", SENHA)).json()
    assert d["resumo"]["cobertura_pct"] == 100.0 and d["aderencia"]["avisos"] == 7
