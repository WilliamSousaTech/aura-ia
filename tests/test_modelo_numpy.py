"""Paridade PyTorch x NumPy e independência de PyTorch do servidor."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ia.pesos import nomes_dos_pesos
from servidor.modelo_numpy import ModeloNumpy

RAIZ = Path(__file__).resolve().parents[1]


def test_servidor_nao_importa_pytorch():
    codigo = (f"import sys; sys.path.insert(0, {str(RAIZ)!r}); "
              "import servidor.modelo_numpy, ia.gerar, ia.contexto, ia.texto, ia.vocab, ia.sequencia; "
              "sys.exit(1 if any(m == 'torch' or m.startswith('torch.') for m in sys.modules) else 0)")
    r = subprocess.run([sys.executable, "-B", "-c", codigo], cwd=RAIZ, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def _pesos_falsos(vocab=20, bloco=8, n_layer=1, n_head=2, n_embd=8):
    rng = np.random.default_rng(0)
    p = {n: rng.normal(size=(1,)).astype(np.float32) for n in nomes_dos_pesos(n_layer)}
    p["wte"] = rng.normal(size=(vocab, n_embd)).astype(np.float32)
    p["wpe"] = rng.normal(size=(bloco, n_embd)).astype(np.float32)
    p["head.w"] = rng.normal(size=(n_embd, vocab)).astype(np.float32)
    return p, dict(vocab_size=vocab, block_size=bloco, n_layer=n_layer, n_head=n_head, n_embd=n_embd)


def test_pesos_incompletos_ou_com_forma_errada_sao_recusados():
    p, kw = _pesos_falsos()
    p.pop("lnf.b")
    with pytest.raises(ValueError, match="incompletos"):
        ModeloNumpy(p, **kw)
    p, kw = _pesos_falsos()
    p["wte"] = p["wte"][:5]
    with pytest.raises(ValueError, match="formas"):
        ModeloNumpy(p, **kw)
    with pytest.raises(ValueError, match="divisível"):
        ModeloNumpy(_pesos_falsos()[0], vocab_size=20, block_size=8, n_layer=1, n_head=3, n_embd=8)


@pytest.fixture(scope="module")
def treinado(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from ia import modelo as m
    pasta = tmp_path_factory.mktemp("modelo")
    torch.manual_seed(0)
    cfg = m.ConfigModelo(vocab_size=40, block_size=24, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    modelo = m.TransformerPequeno(cfg)
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-2)
    ids = torch.randint(0, 40, (8, 20))
    for _ in range(30):                      # pesos "de verdade" (não só o sorteio inicial)
        perda = m.perda_mascarada(modelo(ids[:, :-1]), ids[:, 1:], torch.ones(8, 19))
        opt.zero_grad()
        perda.backward()
        opt.step()
    modelo.eval()
    m.exportar_npz(modelo, pasta / "pesos.npz")
    return torch, modelo, pasta, cfg


def test_notas_de_todas_as_posicoes_batem(treinado):
    torch, modelo, pasta, cfg = treinado
    np_modelo = ModeloNumpy(dict(np.load(pasta / "pesos.npz")), cfg.vocab_size, cfg.block_size, cfg.n_layer,
                            cfg.n_head, cfg.n_embd)
    for tamanho in (1, 2, 7, 24):
        ids = list(np.random.default_rng(tamanho).integers(0, 40, tamanho))
        esperado = modelo(torch.tensor([ids]))[0].detach().numpy()
        obtido = np_modelo.notas_de_todas_as_posicoes(ids)
        assert obtido.shape == esperado.shape
        np.testing.assert_allclose(obtido, esperado, atol=2e-5, rtol=1e-4)

def test_so_a_ultima_posicao(treinado):
    torch, modelo, pasta, cfg = treinado
    np_modelo = ModeloNumpy(dict(np.load(pasta / "pesos.npz")), cfg.vocab_size, cfg.block_size, cfg.n_layer,
                            cfg.n_head, cfg.n_embd)
    ids = [3, 9, 1, 30, 22]
    np.testing.assert_allclose(np_modelo.notas(ids), modelo(torch.tensor([ids]))[0, -1].detach().numpy(),
                               atol=2e-5, rtol=1e-4)

def test_carregar_da_pasta_e_gerar_o_mesmo_texto(treinado, tmp_path):
    torch, modelo, pasta, cfg = treinado
    from ia import contexto as c
    from ia import treinar as tr
    from ia import modelo as m
    from ia.gerar import Gerador
    from ia.vocab import construir_vocabulario
    # vocabulário de verdade, para usar o Gerador completo: modelo novo com o tamanho certo
    vocab = construir_vocabulario(["estudo", "faculdade"], ["oi", "agora"], ["a", "umidade", "está", "seco", ".", "<umid>"])
    torch.manual_seed(1)
    cfg2 = m.ConfigModelo(len(vocab), 96, 2, 2, 16, 0.0)
    modelo2 = m.TransformerPequeno(cfg2).eval()
    tr.salvar_modelo(tmp_path / "x", modelo2, vocab, ["estudo", "faculdade", "livre"], {"ok": 1})
    np_modelo, vocab2, config = ModeloNumpy.carregar(tmp_path / "x")
    assert vocab2.itos == vocab.itos and config["arquitetura"]["n_layer"] == 2

    def fn_torch(ids):
        with torch.no_grad():
            return modelo2(torch.tensor([ids]))[0, -1].numpy()

    ctx = ("d_qua", "h10", "s_ok", "t_amena", "u_seca", "l_media")
    a = Gerador(vocab, fn_torch).gerar(ctx, ["oi", "agora"], {"<umid>"}, temperatura=0)
    b = Gerador(vocab2, np_modelo.notas).gerar(ctx, ["oi", "agora"], {"<umid>"}, temperatura=0)
    assert a == b or (a.intencao == b.intencao and a.atividade == b.atividade and a.resposta == b.resposta)
    assert abs(a.prob_atividade - b.prob_atividade) < 1e-3


def test_entradas_invalidas(tmp_path):
    p, kw = _pesos_falsos()
    m = ModeloNumpy(p, **kw)
    for ruim in ([], [0] * 9, [20], [-1], [1.5]):
        with pytest.raises(ValueError):
            m.notas(ruim)


def test_carregar_pasta_inexistente_ou_estragada(tmp_path):
    with pytest.raises(OSError):
        ModeloNumpy.carregar(tmp_path / "nao_existe")
    (tmp_path / "config.json").write_text(json.dumps({"arquitetura": {"vocab_size": 5}}), encoding="utf-8")
    with pytest.raises(ValueError, match="arquitetura"):
        ModeloNumpy.carregar(tmp_path)


@pytest.mark.parametrize("config", [
    [], "texto", {"sem": "arquitetura"}, {"arquitetura": [1, 2]},
    {"arquitetura": {"vocab_size": 20, "block_size": 8, "n_layer": 1, "n_head": 2}},                      # falta n_embd
    {"arquitetura": {"vocab_size": 20, "block_size": 8, "n_layer": 1, "n_head": 2, "n_embd": "8"}},       # texto, não número
    {"arquitetura": {"vocab_size": 20, "block_size": 8, "n_layer": 0, "n_head": 2, "n_embd": 8}},         # zero camadas
    {"arquitetura": {"vocab_size": 20, "block_size": 8, "n_layer": 1, "n_head": 2, "n_embd": True}},      # booleano
])
def test_config_sem_arquitetura_completa_e_recusado(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError):
        ModeloNumpy.carregar(tmp_path)


def _pasta_com_vocab(tmp_path, diferenca_no_config, versao=None):
    """Pasta de modelo falso; o config diz vocab_size = tamanho do vocab.json + `diferenca_no_config`."""
    from ia.vocab import construir_vocabulario
    vocab = construir_vocabulario(["estudo"], ["oi"], ["a", "."])
    pesos, arq = _pesos_falsos(vocab=len(vocab))
    arq["vocab_size"] = len(vocab) + diferenca_no_config
    np.savez(tmp_path / "pesos.npz", **pesos)
    vocab.salvar(tmp_path / "vocab.json")
    from ia.contexto import VERSAO_FORMATO
    config = {"versao": VERSAO_FORMATO if versao is None else versao, "arquitetura": arq}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return len(vocab)


def test_vocabulario_de_outro_modelo_e_recusado(tmp_path):
    _pasta_com_vocab(tmp_path, diferenca_no_config=1)
    with pytest.raises(ValueError, match="vocab.json"):
        ModeloNumpy.carregar(tmp_path)


def test_pasta_coerente_carrega(tmp_path):
    n = _pasta_com_vocab(tmp_path, diferenca_no_config=0)
    modelo, vocab, config = ModeloNumpy.carregar(tmp_path)
    assert modelo.vocab_size == n == len(vocab) and config["arquitetura"]["n_embd"] == 8


@pytest.mark.parametrize("versao", [1, "2", 99])
def test_modelo_de_formato_antigo_e_recusado(tmp_path, versao):
    _pasta_com_vocab(tmp_path, diferenca_no_config=0, versao=versao)
    with pytest.raises(ValueError, match="treine de novo"):
        ModeloNumpy.carregar(tmp_path)
