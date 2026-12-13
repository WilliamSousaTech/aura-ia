"""Testes das mudanças da v1.1 (13/12/2026): leituras simuladas, consulta por período, plano só com "quando",
correção do começo do trecho copiado, recusa quando as regras só acham "conselho" e a gramática nova."""
import random
from datetime import date, datetime

import pytest

from coleta import leituras_sinteticas as ls
from coleta import preparar as pp
from coleta import rotina as ro
from ia import contexto as c
from ia import gerador_corpus as gc
from ia.vocab import construir_vocabulario
from servidor import memoria as mem
from servidor import respostas_modelo as rm
from servidor import respostas_regras as rr

HOJE = date(2026, 12, 16)          # quarta
SEMANA = {"qua": [{"inicio": "08:00", "fim": "11:00", "atividade": "trabalho"},
                  {"inicio": "14:00", "fim": "18:00", "atividade": "faculdade"},
                  {"inicio": "20:00", "fim": "22:00", "atividade": "academia"}]}
MEMORIA = {"eventos": {"e1": {"oque": "cinema", "data": "2026-12-16", "periodo": "noite", "hora": None},
                       "e2": {"oque": "dentista", "data": "2026-12-16", "periodo": None, "hora": 9}}}


# ------------------------------------------------------------------ leituras simuladas
def test_leituras_sinteticas_sao_deterministicas_e_validas():
    a, b = ls.gerar(dias=2, semente=7), ls.gerar(dias=2, semente=7)
    assert a == b and a != ls.gerar(dias=2, semente=8)
    assert all(a[i].ts < a[i + 1].ts for i in range(len(a) - 1))
    for x in a:
        assert pp.FAIXAS["temp_c"][0] <= x.temp_c <= pp.FAIXAS["temp_c"][1]
        assert pp.FAIXAS["umid_pct"][0] <= x.umid_pct <= pp.FAIXAS["umid_pct"][1]
        assert 0 <= x.ldr <= 4095
    assert 2 * 1440 * 0.9 < len(a) <= 2 * 1440             # uma por minuto, com alguns buracos


def test_leituras_sinteticas_cobrem_as_faixas_do_contexto():
    leituras = ls.gerar()
    t = [x.temp_c for x in leituras]
    assert min(t) < 26 and max(t) >= 31                    # amena, quente e muito quente aparecem
    u = [x.umid_pct for x in leituras]
    assert min(u) < 30 and max(u) > 60                     # seca, confortável e úmida aparecem
    luz = [x.ldr for x in leituras]
    assert min(luz) < 1200 and max(luz) >= 2800


def test_leituras_sinteticas_recusam_parametros_ruins():
    with pytest.raises(ValueError):
        ls.gerar(inicio=datetime(2026, 1, 1))              # sem fuso
    with pytest.raises(ValueError):
        ls.gerar(dias=0)


def test_preparar_com_leituras_sinteticas_nao_precisa_de_raw(tmp_path):
    m = pp.preparar(raw=tmp_path / "raw_que_nao_existe", processed=tmp_path / "p", curated=tmp_path / "c",
                    params={"leituras": "sinteticas", "dias_sinteticos": 6, "n_treino": 60, "n_validacao": 30,
                            "n_teste": 30, "n_cobertura": 20}, log=lambda *_: None)
    assert m["qualidade_leituras"]["origem"] == "sinteticas"
    assert m["dataset"].startswith("aura-sintetico-v") and m["raw"] == {}
    assert (tmp_path / "c" / "treino.jsonl").exists()


def test_preparar_recusa_origem_desconhecida(tmp_path):
    with pytest.raises(ValueError, match="leituras"):
        pp.preparar(raw=tmp_path, processed=tmp_path / "p", curated=tmp_path / "c", params={"leituras": "inventadas"},
                    log=lambda *_: None)


# ------------------------------------------------------------------ memória
def test_consulta_por_periodo_mostra_so_aquele_periodo():
    noite = mem.consulta("semana", ["f_dia_hoje", "f_per_noite"], "o que tenho hoje a noite", MEMORIA, SEMANA, HOJE)
    assert noite.startswith("hoje à noite você tem:")
    assert "academia" in noite and "cinema" in noite
    assert "faculdade" not in noite and "dentista" not in noite
    manha = mem.consulta("semana", ["f_dia_hoje", "f_per_manha"], "o que tenho hoje de manha", MEMORIA, SEMANA, HOJE)
    assert "trabalho" in manha and "dentista" in manha and "cinema" not in manha
    vazio = mem.consulta("semana", ["f_dia_amanha", "f_per_noite"], "e amanha a noite", {}, SEMANA, HOJE)
    assert vazio == "amanhã à noite não tem nada marcado"


def test_consulta_do_dia_inteiro_continua_igual():
    dia = mem.consulta("semana", ["f_dia_hoje"], "o que tenho hoje", MEMORIA, SEMANA, HOJE)
    assert all(x in dia for x in ("trabalho", "faculdade", "academia", "cinema", "dentista"))


@pytest.mark.parametrize("frase,esperado", [
    ("hoje a noite vou no cinema", True), ("sexta tenho prova", True), ("tenho dentista as 10", True),
    ("amanha cedo vou na feira", True), ("vou na academia 19h", True),
    ("escreve um codigo em python", False), ("me fala sobre a guerra fria", False), ("vou no cinema", False),
])
def test_plano_precisa_dizer_quando(frase, esperado):
    assert mem.tem_tempo(frase) is esperado


def test_plano_sem_quando_nao_vira_proposta():
    assert mem.proposta("plano", ["f_dia_hoje", "f_oque", "<c4>"], "escreve um codigo em python", HOJE, 1) is None
    p = mem.proposta("plano", ["f_dia_hoje", "f_per_noite", "f_oque", "<c5>"], "hoje a noite vou no cinema", HOJE, 1)
    assert p["item"]["oque"] == "cinema"


@pytest.mark.parametrize("frase,ficha,oque", [
    ("tenho prova de cálculo amanhã às 10h", ["f_dia_amanha", "f_h_10", "f_oque", "<c2>", "<c3>"], "prova de cálculo"),
    ("hoje às 20h tenho jantar com a família", ["f_dia_hoje", "f_h_20", "f_oque", "<c5>", "<c6>", "<c7>"],
     "jantar com a família"),
    ("hoje às 19h tenho reunião do projeto", ["f_dia_hoje", "f_h_19", "f_oque", "<c5>", "<c6>"], "reunião do projeto"),
    ("vou na casa da minha avó amanhã", ["f_dia_amanha", "f_oque", "<c2>", "<c3>", "<c4>", "<c5>"], "casa da minha avó"),
])
def test_trecho_copiado_nao_comeca_com_preposicao(frase, ficha, oque):
    assert mem.proposta("plano", ficha, frase, HOJE, 1)["item"]["oque"] == oque


def test_preposicao_sozinha_continua_sem_proposta():
    assert mem.proposta("plano", ["f_dia_hoje", "f_oque", "<c2>"], "Rotina completa de hoje", HOJE, 1) is None


# ------------------------------------------------------------------ servidor
class _ModeloQueNaoDeveSerChamado:
    def notas(self, ids):
        raise AssertionError("com quase tudo desconhecido o modelo não é chamado")


_VOCAB = construir_vocabulario(["estudo"], ["o", "que", "como", "fazer"], ["entendi", "."])


def test_quase_tudo_desconhecido_e_regras_so_acham_conselho_vira_recusa():
    responder = rm.criar_responder(_ModeloQueNaoDeveSerChamado(), _VOCAB, fallback=rr.responder)
    assert rr.detectar_intencao("como fazer pão de queijo") == "conselho"      # "fazer" casa a lista de conselho
    r = responder("como fazer pão de queijo", {}, {})
    assert r["intencao"] == "desconhecida" and r["resposta"] == rr.recusar()["resposta"]
    assert "memoria_proposta" not in r and "atividade_relatada" not in r


def test_quase_tudo_desconhecido_com_assunto_da_aura_continua_nas_regras():
    responder = rm.criar_responder(_ModeloQueNaoDeveSerChamado(), _VOCAB, fallback=lambda t, e, c: {
        "resposta": "REGRAS", "origem_resposta": "provisorio", "incerteza": "", "intencao": "temperatura"})
    assert responder("calorzao danado", {}, {})["resposta"] == "REGRAS"


# ------------------------------------------------------------------ gramática
def _gramatica():
    return gc.carregar_gramatica(gc.atividades_do_modelo(ro.ler_rotina("rotina.yaml")))


def test_semana_sem_dia_e_por_periodo_geram_ficha_certa():
    g = _gramatica()
    rng = random.Random(5)
    vistos = set()
    for _ in range(400):
        fala, ficha = gc.compor_memoria(rng, g, "semana")
        texto = " ".join(fala)
        assert "pra na " not in texto and "pra no " not in texto
        if any(t.startswith("f_per_") for t in ficha):
            vistos.add("periodo")
            assert any(t.startswith("f_dia_") for t in ficha)
        if ficha == ["f_dia_hoje"]:
            vistos.add("hoje")
    assert vistos == {"periodo", "hoje"}


def test_semana_periodo_precisa_de_dia_e_periodo():
    g = _gramatica()
    g["memoria"]["semana_periodo"] = ["o que tenho {dia}"]
    with pytest.raises(ValueError, match="semana_periodo"):
        gc.validar_gramatica(g, gc.atividades_do_modelo(ro.ler_rotina("rotina.yaml")))


def test_pesos_das_intencoes_somam_um():
    assert abs(sum(gc.PESOS_INTENCAO.values()) - 1.0) < 1e-9
    assert set(gc.PESOS_INTENCAO) == set(c.INTENCOES)
