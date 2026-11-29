"""Testes do portão de qualidade (decide se o modelo novo vai para o site)."""
import copy
import json

import pytest

from ia import portao as po

BOM = {"perda_teste": 0.09,
       "geracao_no_teste": {"exemplos": 150, "intencao": 1.0, "terminou_sozinho": 1.0,
                            "marcadores_corretos_sem_trava": 1.0, "atividade": 0.0},
       "baselines_no_teste": {"intencao_por_palavras_chave": 0.71}}


def com(caminho, valor):
    r = copy.deepcopy(BOM)
    alvo = r
    for k in caminho[:-1]:
        alvo = alvo[k]
    alvo[caminho[-1]] = valor
    return r


def test_relatorio_bom_e_aprovado_mesmo_com_atividade_zero():
    assert po.motivos_para_reprovar(BOM) == []


@pytest.mark.parametrize("caminho, valor, trecho", [
    (("perda_teste",), 0.5, "perda"),
    (("geracao_no_teste", "exemplos"), 49, "teste pequeno"),
    (("geracao_no_teste", "intencao"), 0.70, "palavras-chave"),
    (("geracao_no_teste", "terminou_sozinho"), 0.94, "terminaram"),
    (("geracao_no_teste", "marcadores_corretos_sem_trava"), 0.98, "marcadores"),
])
def test_cada_criterio_reprova_no_limite(caminho, valor, trecho):
    motivos = po.motivos_para_reprovar(com(caminho, valor))
    assert len(motivos) == 1 and trecho in motivos[0]


@pytest.mark.parametrize("caminho, valor", [
    (("perda_teste",), 0.4999), (("geracao_no_teste", "exemplos"), 50), (("geracao_no_teste", "intencao"), 0.71),
    (("geracao_no_teste", "terminou_sozinho"), 0.95), (("geracao_no_teste", "marcadores_corretos_sem_trava"), 0.99),
])
def test_cada_criterio_aprova_no_limite(caminho, valor):
    assert po.motivos_para_reprovar(com(caminho, valor)) == []


@pytest.mark.parametrize("ruim", [[], "x", {}, com(("perda_teste",), "0.1"), com(("perda_teste",), None),
                                  com(("perda_teste",), float("nan")), com(("perda_teste",), True),
                                  com(("geracao_no_teste",), [])])
def test_relatorio_incompleto_levanta_erro(ruim):
    with pytest.raises(ValueError):
        po.motivos_para_reprovar(ruim)


def test_linha_de_comando(tmp_path, capsys):
    bom, ruim = tmp_path / "bom.json", tmp_path / "ruim.json"
    bom.write_text(json.dumps(BOM), encoding="utf-8")
    ruim.write_text(json.dumps(com(("perda_teste",), 3.0)), encoding="utf-8")
    assert po.principal([str(bom)]) == 0 and "APROVADO" in capsys.readouterr().out
    assert po.principal([str(ruim)]) == 1 and "perda" in capsys.readouterr().out
    assert po.principal([str(tmp_path / "nao_existe.json")]) == 1
    (tmp_path / "estragado.json").write_text("{", encoding="utf-8")
    assert po.principal([str(tmp_path / "estragado.json")]) == 1
