"""O Transformer treinado, rodando só com NumPy (sem PyTorch). É o que roda no servidor.

As contas são as mesmas de ia/modelo.py, uma a uma (há um teste que compara as duas saídas):
    x = embedding(token) + embedding(posição)
    repete n_layer vezes:  x = x + atenção(LayerNorm(x));   x = x + MLP(LayerNorm(x))
    notas = LayerNorm(x) · matriz_de_saída
Por que NumPy: o PyTorch passa de 500 MB e não cabe no pacote do servidor na nuvem; os pesos treinados, sim (~1 MB).

Sem estado entre chamadas (os pesos são só lidos): é seguro chamar de várias threads.
"""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from typing import List, Tuple

import numpy as np

from ia.pesos import nomes_dos_pesos
from ia.vocab import Vocabulario

EPS_LAYERNORM = 1e-5


def _layer_norm(x: np.ndarray, peso: np.ndarray, vies: np.ndarray) -> np.ndarray:
    media = x.mean(axis=-1, keepdims=True)
    variancia = x.var(axis=-1, keepdims=True)           # variância "populacional", como no PyTorch
    return (x - media) / np.sqrt(variancia + np.float32(EPS_LAYERNORM)) * peso + vies


def _gelu(x: np.ndarray) -> np.ndarray:
    """GELU aproximada por tanh (a mesma de nn.GELU(approximate="tanh"))."""
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(np.float32(math.sqrt(2.0 / math.pi)) * (x + np.float32(0.044715) * x ** 3)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
