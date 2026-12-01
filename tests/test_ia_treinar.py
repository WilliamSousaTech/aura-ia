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


def test_lr_aquece_e_depois_cai():
    lrs = [tr.lr_no_passo(i, 1000, 1e-2) for i in range(1000)]
    assert lrs[0] < lrs[50] < lrs[99] and lrs[99] == pytest.approx(1e-2 * 100 / 100, rel=0.05)
    assert lrs[200] > lrs[600] > lrs[999] >= 1e-3 * 0.99


def test_treino_reduz_o_erro_e_aprende_intencao_e_atividade(tmp_path):
    # 17 intenções e uma gramática grande (com "o que tenho hoje as 19"): o modelo mínimo precisa de ~800 passos
    rel = tr.executar(leituras(), CFG, ROTINA, [], tmp_path / "m", passos=800, lote=32, semente=1, log=lambda s: None,
                      **{**PEQUENO, "n_treino": 2000})
    assert rel["perda_teste"] < 0.25 * rel["perda_inicial_esperada"]
    t, b = rel["acuracia_teste_com_roteiro_certo"], rel["baselines_no_teste"]
    assert t["intencao"] > 0.9 and t["intencao"] > b["intencao_mais_frequente"] + 0.3
    assert t["atividade"] > b["atividade_mais_frequente"] + 0.2
    assert rel["geracao_no_teste"]["terminou_sozinho"] > 0.9
    assert rel["avisos"] and rel["parametros"] > 0


def test_arquivos_salvos_e_recarregaveis(tmp_path):
    tr.executar(leituras(), CFG, ROTINA, [], tmp_path / "m", passos=60, lote=16, semente=1, log=lambda s: None, **PEQUENO)
    pasta = tmp_path / "m"
    assert {p.name for p in pasta.iterdir()} == {"pesos.npz", "vocab.json", "config.json", "relatorio.json"}
    config = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
    assert config["versao"] == tr.VERSAO_MODELO and config["arquitetura"]["n_embd"] == 32 and "livre" in config["atividades"]
    assert "aviso" in config and "treinado_em" in config
    vocab = Vocabulario.carregar(pasta / "vocab.json")
    pesos = np.load(pasta / "pesos.npz")
    assert set(pesos.files) == set(mdl.nomes_dos_pesos(2)) and pesos["wte"].shape == (len(vocab), 32)


def test_mesma_semente_mesmo_historico(tmp_path):
    a = tr.executar(leituras(), CFG, ROTINA, [], tmp_path / "a", passos=40, lote=16, semente=5, log=lambda s: None, **PEQUENO)
    b = tr.executar(leituras(), CFG, ROTINA, [], tmp_path / "b", passos=40, lote=16, semente=5, log=lambda s: None, **PEQUENO)
    assert [h["perda_validacao"] for h in a["historico"]] == [h["perda_validacao"] for h in b["historico"]]
    assert a["perda_teste"] == b["perda_teste"]


def test_parada_antecipada_para_antes_do_fim(corpus_e_vocab):
    corpus, vocab = corpus_e_vocab
    dados = {p: tr.codificar_conjunto(corpus[p], vocab) for p in gc.PARTES}
    cfg = mdl.ConfigModelo(len(vocab), 96, 1, 2, 16, 0.0)
    # lr = 0: nada aprende, a validação nunca melhora depois da primeira medida -> para na paciência
    _, hist = tr.treinar(dados["treino"], dados["validacao"], vocab, cfg, passos=400, lote=16, lr=0.0,
                         avaliar_a_cada=20, paciencia=2)
    assert len(hist) == 3 and hist[-1]["passo"] == 60


def test_o_melhor_modelo_e_o_devolvido(corpus_e_vocab):
    corpus, vocab = corpus_e_vocab
    dados = {p: tr.codificar_conjunto(corpus[p], vocab) for p in gc.PARTES}
    cfg = mdl.ConfigModelo(len(vocab), 96, 1, 2, 16, 0.0)
    modelo, hist = tr.treinar(dados["treino"], dados["validacao"], vocab, cfg, passos=120, lote=16, avaliar_a_cada=40)
    assert tr.perda_media(modelo, dados["validacao"]) == pytest.approx(min(h["perda_validacao"] for h in hist), abs=2e-3)


def test_baselines_tem_as_quatro_comparacoes(corpus_e_vocab):
    corpus, _ = corpus_e_vocab
    b = tr.baselines(corpus["treino"], corpus["teste"], ROTINA)
    assert set(b) == {"atividade_mais_frequente", "atividade_so_pela_rotina", "intencao_mais_frequente",
                      "intencao_por_palavras_chave"}
    assert all(0.0 <= v <= 1.0 for v in b.values())


def test_marcadores_do_contexto():
    sempre = {"<prox>", "<tempo>", "<evento>", "<fato>", "<info>"}   # vêm da rotina e da memória, não do sensor
    assert tr._marcadores(("d_qua", "h10", "p_manha", "r_nenhum", "s_ok", "t_amena", "u_seca", "l_media")) == {"<temp>", "<umid>"} | sempre
    assert tr._marcadores(("d_qua", "h10", "p_manha", "r_nenhum", "s_ok", "t_nd", "u_seca", "l_media")) == {"<umid>"} | sempre
    assert tr._marcadores(("d_qua", "h10", "p_manha", "r_nenhum", "s_nd", "t_nd", "u_nd", "l_nd")) == sempre


def test_linha_de_comando_e_erro_claro_sem_dados(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(RAIZ)
    escrever_csv(str(tmp_path / "l.csv"), leituras()[:10])
    assert tr.main(["--csv", str(tmp_path / "l.csv"), "--relatos", str(tmp_path / "x.csv"), "--saida", str(tmp_path / "m")]) == 1
    assert "poucas leituras" in capsys.readouterr().err


def test_linha_de_comando_treina_e_imprime_relatorio(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(RAIZ)
    escrever_csv(str(tmp_path / "l.csv"), leituras())
    codigo = tr.main(["--csv", str(tmp_path / "l.csv"), "--relatos", str(tmp_path / "x.csv"), "--saida", str(tmp_path / "m"),
                      "--passos", "40", "--lote", "8", "--camadas", "1", "--embd", "16", "--cabecas", "2"])
    saida = capsys.readouterr().out
    assert codigo == 0 and "RESULTADO NO TESTE" in saida and "Avisos:" in saida and (tmp_path / "m" / "pesos.npz").exists()
