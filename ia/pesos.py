"""Nomes dos pesos no arquivo .npz. Sem PyTorch: o treino grava com estes nomes e o servidor lê com eles."""
from __future__ import annotations

from typing import Tuple

_PARTES_DO_BLOCO = ("ln1.w", "ln1.b", "qkv.w", "qkv.b", "atn_proj.w", "atn_proj.b", "ln2.w", "ln2.b",
                    "fc.w", "fc.b", "mlp_proj.w", "mlp_proj.b")


def nomes_dos_pesos(n_layer: int) -> Tuple[str, ...]:
    nomes = ["wte", "wpe"]
    for i in range(n_layer):
        nomes += [f"b{i}.{parte}" for parte in _PARTES_DO_BLOCO]
    return tuple(nomes + ["lnf.w", "lnf.b", "head.w"])
