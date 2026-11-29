"""Testes de servidor/memoria.py: ficha -> proposta, validação, formatação e consultas."""
from datetime import date

import pytest

from ia import texto as tx
from servidor import memoria as mem

HOJE = date(2026, 11, 28)          # sábado


def test_palavras_originais_alinhadas_com_tokens():
    for frase in ("Meu professor de MLOps é o Gabriel", "oq tenho de Cálculo hj?", "vc vai à Igreja São José"):
        assert len(tx.palavras_originais(frase)) == len([t for t in tx.tokens_usuario(frase) if t != "?"])


def test_ler_ficha_copia_as_palavras_apontadas():
    f = mem.ler_ficha(["f_dia_amanha", "f_per_noite", "f_oque", "<c4>", "<c5>"],
                      ["amanha", "a", "noite", "tenho", "prova", "final"])
    assert f["dia"] == "amanha" and f["periodo"] == "noite" and f["oque"] == "prova final"


def test_ponteiro_fora_da_frase_e_ignorado():
    assert mem.ler_ficha(["f_oque", "<c9>"], ["vou", "ao", "mercado"])["oque"] is None


@pytest.mark.parametrize("dia, esperado", [("hoje", date(2026, 11, 28)), ("amanha", date(2026, 11, 29)),
                                           ("sab", date(2026, 11, 28)), ("seg", date(2026, 11, 30)),
                                           ("sex", date(2026, 12, 4))])
def test_data_do_dia(dia, esperado):
    assert mem._data_do_dia(dia, HOJE) == esperado


def test_propostas_de_plano_professor_e_aula():
    p = mem.proposta("plano", ["f_dia_hoje", "f_per_tarde", "f_oque", "<c5>"], "hoje a tarde vou na Igreja", HOJE, 1)
    assert p["tipo"] == "eventos" and p["item"]["oque"] == "Igreja" and mem.formatar(p, HOJE) == "Igreja, hoje à tarde"
    p = mem.proposta("ensinar", ["f_materia", "<c3>", "f_prof", "<c6>"], "meu professor de MLOps é o Gabriel", HOJE, 1)
    assert mem.formatar(p, HOJE) == "o professor de MLOps é Gabriel"
    p = mem.proposta("ensinar", ["f_dia_seg", "f_rep", "f_h_19", "f_materia", "<c3>"],
                     "tenho aula de Cálculo toda segunda às 19h", HOJE, 1)
    assert p["tipo"] == "aulas" and mem.formatar(p, HOJE) == "aula de Cálculo toda segunda às 19h"
    assert mem.proposta("ensinar", ["f_materia", "<c3>"], "tenho aula de calculo", HOJE, 1) is None
    assert mem.proposta("semana", [], "quais aulas", HOJE, 1) is None


def test_validar_limpa_e_recusa_lixo():
    ok = mem.validar({"tipo": "eventos", "item": {"oque": " Igreja ", "data": "2026-11-28", "periodo": "tarde",
                                                 "hora": None, "extra": "x"}})
    assert ok == {"tipo": "eventos", "item": {"oque": "Igreja", "data": "2026-11-28", "periodo": "tarde", "hora": None}}
    for ruim in (None, {"tipo": "x"}, {"tipo": "eventos", "item": {"oque": "a" * 80, "data": "2026-11-28"}},
                 {"tipo": "aulas", "item": {"materia": "Cálculo", "dia": "seg", "hora": 30}},
                 {"tipo": "professores", "item": {"materia": "MLOps", "prof": "<b>"}}):
        with pytest.raises(ValueError):
            mem.validar(ruim)


MEMORIA = {"professores": {"-a": {"materia": "MLOps", "prof": "Gabriel"}, "-b": {"materia": "Cálculo", "prof": "Ana"}},
           "aulas": {"-c": {"materia": "Cálculo", "dia": "seg", "periodo": None, "hora": 19}},
           "eventos": {"-d": {"oque": "igreja", "data": "2026-11-28", "periodo": "noite", "hora": None}}}
SEMANA = {"sab": [{"inicio": "08:00", "fim": "10:00", "atividade": "academia"}],
          "seg": [{"inicio": "19:00", "fim": "22:30", "atividade": "faculdade"}]}


def test_consultas():
    assert mem.consulta("perguntar_fato", ["f_materia", "<c5>"], "quem e o professor de mlops", MEMORIA, SEMANA,
                        HOJE) == "o professor de MLOps é Gabriel"
    geral = mem.consulta("perguntar_fato", [], "quais os professores tenho", MEMORIA, SEMANA, HOJE)
    assert "MLOps: Gabriel" in geral and "Cálculo: Ana" in geral
    assert "Cálculo" in mem.consulta("perguntar_fato", [], "quais materias eu tenho", MEMORIA, SEMANA, HOJE)
    hoje = mem.consulta("semana", ["f_dia_hoje"], "o que tenho hoje", MEMORIA, SEMANA, HOJE)
    assert hoje.startswith("hoje você tem") and "academia 08:00–10:00" in hoje and "igreja à noite" in hoje
    semana = mem.consulta("semana", [], "quais aulas tenho na semana", MEMORIA, SEMANA, HOJE)
    assert "segunda: faculdade 19:00–22:30, aula de Cálculo segunda às 19h" in semana
    assert mem.consulta("perguntar_fato", ["f_materia", "<c5>"], "quem e o professor de robotica", MEMORIA, SEMANA,
                        HOJE) is None
    assert mem.consulta("semana", [], "minha semana", {}, {}, HOJE) is None


def test_atividade_planejada_para_agora():
    m = {"eventos": {"-a": {"oque": "Academia", "data": "2026-11-28", "periodo": "tarde"},
                     "-b": {"oque": "igreja", "data": "2026-11-28", "periodo": "noite"}}}
    assert mem.atividade_planejada(m, HOJE, "tarde", ("estudo", "academia")) == "academia"
    assert mem.atividade_planejada(m, HOJE, "noite", ("estudo", "academia")) is None      # igreja não é atividade
    assert mem.atividade_planejada(m, date(2026, 11, 29), "tarde", ("academia",)) is None
