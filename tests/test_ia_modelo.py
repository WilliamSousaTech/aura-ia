"""Testes de ia/modelo.py (PyTorch). Pulados se o PyTorch não estiver instalado."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ia import modelo as m  # noqa: E402

CFG = m.ConfigModelo(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=16, dropout=0.0)


def _novo(semente=0, cfg=CFG):
    torch.manual_seed(semente)
    return m.TransformerPequeno(cfg).eval()


def test_formas_da_saida():
    ids = torch.randint(0, 50, (3, 10))
    assert _novo()(ids).shape == (3, 10, 50)


def test_aceita_so_long_e_sequencia_curta_o_bastante():
    modelo = _novo()
    with pytest.raises(TypeError):
        modelo(torch.zeros(1, 4, dtype=torch.int32))
    with pytest.raises(ValueError):
        modelo(torch.zeros(1, 17, dtype=torch.long))


def test_causal_o_futuro_nao_muda_o_passado():
    modelo = _novo()
    a = torch.randint(0, 50, (1, 12))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 7) % 50                 # muda só as posições 8..11
    sa, sb = modelo(a), modelo(b)
    assert torch.allclose(sa[0, :8], sb[0, :8], atol=1e-6)
    assert not torch.allclose(sa[0, 8:], sb[0, 8:])


def test_pesos_aleatorios_dao_probabilidade_quase_uniforme():
    modelo = _novo()
    with torch.no_grad():
        p = torch.softmax(modelo(torch.randint(0, 50, (2, 6))), dim=-1)
    assert float(p.max().detach()) < 0.1            # nada de "saber" antes de treinar


def test_perda_inicial_perto_de_ln_vocab():
    modelo = _novo()
    ids = torch.randint(0, 50, (8, 12))
    perda = m.perda_mascarada(modelo(ids[:, :-1]), ids[:, 1:], torch.ones(8, 11))
    assert abs(float(perda.detach()) - np.log(50)) < 0.3


def test_perda_so_conta_posicoes_marcadas():
    logits = torch.randn(2, 4, 5)
    alvos = torch.randint(0, 5, (2, 4))
    mascara = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 0]], dtype=torch.float32)
    esperado = torch.nn.functional.cross_entropy(
        torch.stack([logits[0, 2], logits[0, 3], logits[1, 1]]), torch.stack([alvos[0, 2], alvos[0, 3], alvos[1, 1]]))
    assert torch.allclose(m.perda_mascarada(logits, alvos, mascara), esperado, atol=1e-6)
    with pytest.raises(ValueError):
        m.perda_mascarada(logits, alvos, torch.zeros(2, 4))
