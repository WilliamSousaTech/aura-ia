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


# ======================================================================================
# Prints de 01/12/2026: pedidos de rotina viraram "plano" com o que = "hoje", "de", "as"
# ======================================================================================
@pytest.mark.parametrize("texto, util", [("igreja", True), ("prova de cálculo", True), ("MLOps", True),
                                         ("hoje", False), ("de", False), ("as", False), ("hoje, hoje", False),
                                         ("as 19", False), ("19h", False), ("amanhã de manhã", False), ("", False)])
def test_nome_util_separa_nome_de_palavra_de_tempo(texto, util):
    assert tx.nome_util(texto) is util


@pytest.mark.parametrize("frase, ficha", [
    ("Fale a rotina de hoje", ["f_dia_hoje", "f_oque", "<c4>"]),
    ("Rotina completa de hoje", ["f_dia_hoje", "f_oque", "<c2>"]),
    ("Pode me confirmar rotina de hoje para as 19?", ["f_dia_hoje", "f_h_19", "f_oque", "<c7>"]),
])
def test_plano_sem_o_que_de_verdade_nao_vira_proposta(frase, ficha):
    assert mem.proposta("plano", ficha, frase, HOJE, 1) is None


def test_validar_recusa_evento_cujo_nome_e_so_tempo():
    with pytest.raises(ValueError):
        mem.validar({"tipo": "eventos", "item": {"oque": "hoje", "data": "2026-11-28", "periodo": None, "hora": None}})


ROTINA_SEG = {"seg": [{"atividade": "trabalho", "inicio": "08:00", "fim": "11:00"},
                      {"atividade": "almoco_livre", "inicio": "11:00", "fim": "13:00"},
                      {"atividade": "academia", "inicio": "20:00", "fim": "22:00"},
                      {"atividade": "jantar_dormir", "inicio": "22:00", "fim": "24:00"}]}
SEGUNDA = date(2026, 11, 30)
LIXO = {"eventos": {"a": {"oque": "hoje", "data": "2026-11-30", "periodo": None, "hora": None},
                    "b": {"oque": "as", "data": "2026-11-30", "periodo": None, "hora": 19},
                    "c": {"oque": "igreja", "data": "2026-11-30", "periodo": "noite", "hora": None}}}


def test_consulta_do_dia_ignora_lixo_gravado_e_usa_nome_bonito():
    from servidor import respostas_regras as rr
    info = mem.consulta("semana", ["f_dia_hoje"], "o que tenho hoje", LIXO, ROTINA_SEG, SEGUNDA, rr.nome_atividade)
    assert "almoço e tempo livre 11:00–13:00" in info and "igreja à noite" in info
    assert "hoje às" not in info and ", as" not in info and "; as" not in info


def test_consulta_numa_hora_mostra_so_o_que_acontece_nela():
    info = mem.consulta("semana", ["f_dia_hoje", "f_h_21"], "o que tenho hoje as 21", {}, ROTINA_SEG, SEGUNDA)
    assert info == "hoje às 21h você tem: academia 20:00–22:00"
    livre = mem.consulta("semana", ["f_dia_hoje", "f_h_19"], "o que tenho hoje as 19", LIXO, ROTINA_SEG, SEGUNDA)
    assert livre.startswith("hoje às 19h você tem: igreja")      # a igreja é "à noite": 19h é noite
    vazio = mem.consulta("semana", ["f_dia_hoje", "f_h_15"], "o que tenho hoje as 15", {}, ROTINA_SEG, SEGUNDA)
    assert vazio == "hoje às 15h não tem nada marcado na rotina: é tempo livre"
