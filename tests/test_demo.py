"""Modo demonstração: o servidor real, sem Firebase, com o modelo treinado de modelo/."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from servidor import demo
from servidor import respostas_regras as rr

RAIZ = Path(__file__).resolve().parents[1]
TEM_MODELO = (RAIZ / "modelo" / "pesos.npz").is_file()
SENHA = "senha-de-teste-123"


def cliente(responder=rr.responder):
    return TestClient(demo.criar_app_demo(responder=responder, senha=SENHA))


def test_firebase_demo_tem_uma_leitura_recente():
    fb = demo.FirebaseDemo(relogio=lambda: 1_800_000_000)
    leitura = fb.ultima_leitura()
    assert leitura.ts == 1_800_000_000 - 20
    assert (leitura.temp_c, leitura.umid_pct, leitura.ldr) == (27.4, 52.0, 2000)


def test_firebase_demo_guarda_so_em_memoria():
    fb = demo.FirebaseDemo(relogio=lambda: 1_800_000_000)
    fb.registrar_atividade("estudo", ["estudo", "sono"])
    assert fb.avisos_recentes(0, ["estudo"]) == [(1_800_000_000, "estudo")]
    assert fb.avisos_recentes(1_800_000_001) == []
    chave = fb.gravar_memoria("aulas", {"nome": "MLOps"})
    assert fb.ler_memoria() == {"aulas": {chave: {"nome": "MLOps"}}}
    with pytest.raises(ValueError):
        fb.registrar_atividade("inventada", ["estudo"])
    with pytest.raises(ValueError):
        fb.gravar_memoria("senhas", {})


def test_saude_e_pergunta_funcionam_sem_firebase(monkeypatch):
    for var in ("FIREBASE_API_KEY", "FIREBASE_EMAIL", "FIREBASE_SENHA"):
        monkeypatch.delenv(var, raising=False)
    c = cliente()
    assert c.get("/saude").json() == {"ok": True}
    r = c.post("/perguntar", json={"texto": "qual a temperatura?"}, auth=("demo", SENHA))
    assert r.status_code == 200
    assert r.json()["resposta"]


def test_demo_continua_exigindo_senha():
    r = cliente().post("/perguntar", json={"texto": "oi"})
    assert r.status_code == 401


def test_senha_padrao_da_demo(monkeypatch):
    monkeypatch.delenv("SENHA_ACESSO", raising=False)
    c = TestClient(demo.criar_app_demo(responder=rr.responder))
    r = c.post("/perguntar", json={"texto": "oi"}, auth=("demo", demo.SENHA_DEMO))
    assert r.status_code == 200


@pytest.mark.skipif(not TEM_MODELO, reason="modelo/pesos.npz ausente")
def test_respostas_saem_do_modelo_treinado():
    """A prova pedida na avaliação: a API responde com o Transformer de modelo/pesos.npz, não com as regras."""
    resultados = demo.perguntar(["qual a temperatura do quarto?", "o que eu tenho agora?"])
    for r in resultados:
        assert r["http"] == 200
        assert r["origem_resposta"] == "modelo", r
        assert 0.0 <= r["confianca_intencao"] <= 1.0
        assert "Protótipo em calibração" in r["incerteza"]


@pytest.mark.skipif(not TEM_MODELO, reason="modelo/pesos.npz ausente")
def test_pergunta_fora_do_nicho_cai_nas_regras():
    [r] = demo.perguntar(["quem ganhou a copa de 2002?"])
    assert r["http"] == 200
    assert r["origem_resposta"] != "modelo"
