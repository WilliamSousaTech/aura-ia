"""Testes de ia/sequencia.py e ia/gerador_corpus.py (gramática, exemplos, divisão cronológica, relatos)."""
import copy
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from coleta import rotina as ro
from coleta.baixar_firebase import Leitura, escrever_csv
from ia import contexto as c
from ia import gerador_corpus as gc
from ia import sequencia as sq
from ia import texto as tx

RAIZ = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
ROTINA = ro.ler_rotina(str(RAIZ / "rotina.yaml"))
ATIVS = gc.atividades_do_modelo(ROTINA)
G = gc.carregar_gramatica(ATIVS)
T0 = int(datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc).timestamp())   # segunda 09:00 em Fortaleza


def leituras(horas=48, passo=60):
    import math
    out = []
    for i in range(horas * 3600 // passo):
        ts = T0 + i * passo
        out.append(Leitura(ts, 27 + 5 * math.sin(i / 200), 40 + 15 * math.sin(i / 90), int(2000 + 1500 * math.sin(i / 300))))
    return out


@pytest.fixture(scope="module")
def corpus():
    return gc.construir_corpus(leituras(), CFG, ROTINA, G, semente=7, n_treino=1500, n_validacao=300, n_teste=300,
                               n_cobertura=700)


# ------------------------------------------------------------------ sequencia
def test_sequencia_completa_formato():
    seq, ini = sq.sequencia_completa(("d_qua", "h10", "s_ok", "t_amena", "u_seca", "l_media"), ("oi",), "relato",
                                     "estudo", ("ok", "."))
    assert seq == ["<bos>", "d_qua", "h10", "s_ok", "t_amena", "u_seca", "l_media", "<usuario>", "oi", "<intencao>",
                   "i_relato", "<atividade>", "a_estudo", "<resposta>", "ok", ".", "<eos>"]
    assert seq[ini] == "i_relato" and seq[ini - 1] == "<intencao>"


def test_sequencia_longa_demais_e_recusada():
    with pytest.raises(ValueError):
        sq.sequencia_completa(("a",) * 6, (), "relato", "estudo", ("x",) * (sq.MAX_RESPOSTA + 1))


# ------------------------------------------------------------------ gramática
def test_gramatica_real_e_valida_e_cobre_todas_as_atividades():
    for slug in ATIVS:
        assert slug in G["resposta"]["esta"] and G["resposta"]["grupo"][slug] in G["resposta"]["fecho"]


@pytest.mark.parametrize("quebrar, trecho", [
    (lambda g: g["usuario"].pop("umidade"), "usuario.umidade"),
    (lambda g: g["usuario"]["relato_padroes"].append("sem marcador"), "padrão de relato"),
    (lambda g: g["usuario"]["relato_atividades"].update({"inexistente": ["x"]}), "não existe na rotina"),
    (lambda g: g["resposta"]["esta"].pop("estudo"), "resposta.esta.estudo"),
    (lambda g: g["resposta"]["grupo"].update({"estudo": "grupo_que_nao_existe"}), "fecho que não existe"),
    (lambda g: g["resposta"]["umid_numero"].append("sem marcador"), "<umid>"),
    (lambda g: g["resposta"]["temp_numero"].append("sem marcador"), "<temp>"),
    (lambda g: g["resposta"]["resumo"].append("sem partes"), "{partes}"),
    (lambda g: g["resposta"]["partes_umid"].pop("seca"), "partes_umid"),
    (lambda g: g["resposta"]["acao"].update({"agua": []}), "acao.agua"),
    (lambda g: g["resposta"].pop("desconhecida"), "desconhecida"),
])
def test_gramatica_invalida_diz_o_que_falta(quebrar, trecho):
    g = copy.deepcopy(G)
    quebrar(g)
    with pytest.raises(ValueError, match=trecho.replace("{", r"\{").replace("}", r"\}") if "{" in trecho else trecho):
        gc.validar_gramatica(g, ATIVS)


def test_gramatica_que_nao_e_dicionario():
    with pytest.raises(ValueError):
        gc.validar_gramatica([], ATIVS)


# ------------------------------------------------------------------ frases
def _ex(intencao, ctx, atividade="faculdade", semente=1):
    return gc.gerar_exemplo(random.Random(semente), G, ctx, atividade, ["estudo", "faculdade"], "real", 0, intencao)


CTX_OK = c.construir(2, 10, 10, 32.0, 25.0, 1000, CFG)       # muito quente, seca, luz baixa
CTX_ND = c.construir(2, 10, None, None, None, None, CFG)


@pytest.mark.parametrize("intencao", c.INTENCOES)
def test_toda_intencao_gera_exemplo_valido(intencao):
    for s in range(30):
        e = _ex(intencao, CTX_OK, semente=s)
        seq, ini = e.sequencia()
        assert len(seq) <= sq.BLOCK_SIZE and e.intencao == intencao and len(e.resposta) >= 2


def test_pergunta_de_umidade_usa_marcador_e_conselho_de_agua():
    textos = {tx.juntar_resposta(_ex("umidade", CTX_OK, semente=s).resposta) for s in range(40)}
    assert all("<umid>" in t and "água" in t for t in textos)
    assert len(textos) > 3          # há variação de frase


def test_pergunta_de_luz_nao_usa_numero():
    for s in range(20):
        assert not tx.marcadores_em(tx.juntar_resposta(_ex("luz", CTX_OK, semente=s).resposta))


@pytest.mark.parametrize("intencao", ["umidade", "temperatura", "luz", "ambiente", "conselho", "relato", "saudacao"])
def test_sem_leitura_nunca_tem_numero_nem_faixa(intencao):
    for s in range(30):
        resp = tx.juntar_resposta(_ex(intencao, CTX_ND, semente=s).resposta)
        assert not tx.marcadores_em(resp)
        assert "leitura" in resp.lower() or "sensor" in resp.lower()


def test_leitura_velha_avisa_a_idade():
    ctx = c.construir(2, 10, 600, 28.0, 45.0, 2000, CFG)
    textos = [tx.juntar_resposta(_ex("umidade", ctx, semente=s).resposta) for s in range(20)]
    assert all(("alguns minutos" in t) or ("não é de agora" in t) for t in textos)


def test_variavel_com_falha_diz_que_nao_conseguiu_ler():
    ctx = c.construir(2, 10, 10, None, 45.0, 2000, CFG)
    assert "Não consegui ler a temperatura" in tx.juntar_resposta(_ex("temperatura", ctx).resposta)
