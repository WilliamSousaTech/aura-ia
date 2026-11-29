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


def test_o_modelo_aprende_a_decorar_um_lote_pequeno():
    torch.manual_seed(1)
    modelo = m.TransformerPequeno(CFG).train()
    ids = torch.randint(0, 50, (4, 12))
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-2)
    antes = None
    for _ in range(150):
        perda = m.perda_mascarada(modelo(ids[:, :-1]), ids[:, 1:], torch.ones(4, 11))
        antes = float(perda.detach()) if antes is None else antes
        opt.zero_grad()
        perda.backward()
        opt.step()
    assert float(perda.detach()) < 0.3 * antes


def test_todo_peso_recebe_gradiente():
    modelo = m.TransformerPequeno(CFG).train()
    ids = torch.randint(0, 50, (2, 8))
    m.perda_mascarada(modelo(ids[:, :-1]), ids[:, 1:], torch.ones(2, 7)).backward()
    sem = [n for n, p in modelo.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert sem == [] or all("wpe" in n for n in sem)       # posições nunca usadas podem ficar sem gradiente


def test_contagem_de_parametros_bate_com_a_conta():
    e, v, bs, nl = 16, 50, 16, 2
    por_bloco = (2 * e) + (e * 3 * e + 3 * e) + (e * e + e) + (2 * e) + (e * 4 * e + 4 * e) + (4 * e * e + e)
    esperado = v * e + bs * e + nl * por_bloco + 2 * e + e * v
    assert m.contar_parametros(_novo()) == esperado


def test_exportar_npz_tem_todas_as_chaves_e_formas(tmp_path):
    modelo = _novo()
    m.exportar_npz(modelo, tmp_path / "x" / "pesos.npz")
    dados = np.load(tmp_path / "x" / "pesos.npz")
    assert set(dados.files) == set(m.nomes_dos_pesos(CFG.n_layer))
    assert dados["wte"].shape == (50, 16) and dados["head.w"].shape == (16, 50) and dados["b0.qkv.w"].shape == (16, 48)
    assert all(dados[k].dtype == np.float32 for k in dados.files)


@pytest.mark.parametrize("kwargs", [dict(n_embd=15, n_head=4), dict(n_layer=0), dict(dropout=1.0), dict(vocab_size=0)])
def test_config_invalida(kwargs):
    base = dict(vocab_size=10, block_size=8, n_layer=1, n_head=2, n_embd=8, dropout=0.0)
    base.update(kwargs)
    with pytest.raises(ValueError):
        m.ConfigModelo(**base)
