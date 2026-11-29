"""Testes de ia/treinar.py (PyTorch). Usam um modelo minúsculo para rodar em poucos segundos."""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import yaml  # noqa: E402

from coleta import rotina as ro  # noqa: E402
from coleta.baixar_firebase import Leitura, escrever_csv  # noqa: E402
from ia import gerador_corpus as gc  # noqa: E402
from ia import modelo as mdl  # noqa: E402
from ia import treinar as tr  # noqa: E402
from ia.vocab import Vocabulario, construir_vocabulario  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
ROTINA = ro.ler_rotina(str(RAIZ / "rotina.yaml"))
ATIVS = gc.atividades_do_modelo(ROTINA)
G = gc.carregar_gramatica(ATIVS)
T0 = int(datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc).timestamp())
PEQUENO = dict(n_embd=32, n_layer=2, n_head=2, dropout=0.0, n_treino=700, n_validacao=120, n_teste=120,
               n_cobertura=400, n_geracao=20)


def leituras():
    return [Leitura(T0 + i * 60, 27 + 5 * math.sin(i / 200), 40 + 15 * math.sin(i / 90), int(2000 + 1500 * math.sin(i / 300)))
            for i in range(48 * 60)]


@pytest.fixture(scope="module")
def corpus_e_vocab():
    corpus = gc.construir_corpus(leituras(), CFG, ROTINA, G, semente=3, n_treino=300, n_validacao=60, n_teste=60, n_cobertura=100)
    u, r = gc.palavras_do_corpus(corpus["treino"])
    return corpus, construir_vocabulario(ATIVS, u, r)


def test_codificar_conjunto_mascara_so_a_saida(corpus_e_vocab):
    corpus, vocab = corpus_e_vocab
    ids, mascara, inicios = tr.codificar_conjunto(corpus["teste"][:5], vocab)
    assert ids.dtype == torch.long and mascara.dtype == torch.float32
    for i, e in enumerate(corpus["teste"][:5]):
        seq, ini = e.sequencia()
        assert int(inicios[i]) == ini and vocab.token(int(ids[i, ini])).startswith("i_")
        assert float(mascara[i, :ini].sum()) == 0.0                       # contexto e fala: fora da perda
        assert float(mascara[i, ini:len(seq)].sum()) == len(seq) - ini    # intenção, atividade e resposta: dentro
        assert float(mascara[i, len(seq):].sum()) == 0.0                  # preenchimento: fora
        assert (ids[i, len(seq):] == vocab.pad).all()


def test_codificar_conjunto_vazio():
    with pytest.raises(ValueError):
        tr.codificar_conjunto([], construir_vocabulario(ATIVS, [], []))


def test_vocabulario_do_treino_nao_contem_palavra_so_do_teste(corpus_e_vocab):
    corpus, vocab = corpus_e_vocab
    u_tr, r_tr = gc.palavras_do_corpus(corpus["treino"])
    u_te, r_te = gc.palavras_do_corpus(corpus["teste"])
    so_no_teste = (u_te | r_te) - (u_tr | r_tr)
    assert all(p not in vocab.stoi for p in so_no_teste)
