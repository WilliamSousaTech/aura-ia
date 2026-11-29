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
