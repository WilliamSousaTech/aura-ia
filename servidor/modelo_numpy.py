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

from ia.contexto import VERSAO_FORMATO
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


class ModeloNumpy:
    def __init__(self, pesos: dict, vocab_size: int, block_size: int, n_layer: int, n_head: int, n_embd: int) -> None:
        faltando = [n for n in nomes_dos_pesos(n_layer) if n not in pesos]
        if faltando:
            raise ValueError(f"pesos incompletos (faltam {faltando[:3]}...)")
        if n_embd % n_head != 0:
            raise ValueError("n_embd precisa ser divisível por n_head")
        self.w = {k: np.ascontiguousarray(pesos[k], dtype=np.float32) for k in nomes_dos_pesos(n_layer)}
        self.vocab_size, self.block_size = vocab_size, block_size
        self.n_layer, self.n_head, self.n_embd = n_layer, n_head, n_embd
        if self.w["wte"].shape != (vocab_size, n_embd) or self.w["wpe"].shape != (block_size, n_embd) \
                or self.w["head.w"].shape != (n_embd, vocab_size):
            raise ValueError("formas dos pesos não batem com a configuração do modelo")

    @classmethod
    def carregar(cls, pasta) -> Tuple["ModeloNumpy", Vocabulario, dict]:
        """Lê pesos.npz, vocab.json e config.json de uma pasta. ValueError/OSError se algo faltar ou estiver estragado."""
        pasta = Path(pasta)
        config = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
        arq = config.get("arquitetura") if isinstance(config, dict) else None
        chaves = ("vocab_size", "block_size", "n_layer", "n_head", "n_embd")
        if not isinstance(arq, dict) or any(type(arq.get(k)) is not int or arq[k] <= 0 for k in chaves):
            raise ValueError("config.json sem a 'arquitetura' completa do modelo")
        vocab = Vocabulario.carregar(pasta / "vocab.json")
        if arq["vocab_size"] != len(vocab):
            raise ValueError("vocab.json não é o do modelo (tamanhos diferentes)")
        try:
            with np.load(pasta / "pesos.npz", allow_pickle=False) as dados:
                pesos = {k: dados[k] for k in dados.files}
        except (zipfile.BadZipFile, EOFError) as e:
            raise ValueError(f"pesos.npz estragado ({type(e).__name__})") from e
        modelo = cls(pesos, arq["vocab_size"], arq["block_size"], arq["n_layer"], arq["n_head"], arq["n_embd"])
        if config.get("versao") != VERSAO_FORMATO:
            raise ValueError(f"modelo do formato {config.get('versao')!r}, o código espera o {VERSAO_FORMATO}: treine de novo")
        return modelo, vocab, config

    def _checar(self, ids: List[int]) -> np.ndarray:
        if not ids:
            raise ValueError("sequência vazia")
        if len(ids) > self.block_size:
            raise ValueError(f"sequência de {len(ids)} tokens passa do máximo {self.block_size}")
        arr = np.asarray(ids)
        if arr.dtype.kind not in "iu" or arr.min() < 0 or arr.max() >= self.vocab_size:
            raise ValueError("token fora do vocabulário")
        return arr

    def notas_de_todas_as_posicoes(self, ids: List[int]) -> np.ndarray:
        """(T, vocab): as notas da próxima palavra em cada posição (usado nos testes de paridade)."""
        arr = self._checar(ids)
        T, w = len(arr), self.w
        x = w["wte"][arr] + w["wpe"][:T]
        nh, dh = self.n_head, self.n_embd // self.n_head
        futuro = np.triu(np.ones((T, T), dtype=bool), k=1)
        for i in range(self.n_layer):
            p = f"b{i}."
            h = _layer_norm(x, w[p + "ln1.w"], w[p + "ln1.b"])
            qkv = h @ w[p + "qkv.w"] + w[p + "qkv.b"]                                  # (T, 3C)
            q, k, v = (qkv[:, j * self.n_embd:(j + 1) * self.n_embd].reshape(T, nh, dh).transpose(1, 0, 2)
                       for j in range(3))                                                # (cabeças, T, dh)
            notas = (q @ k.transpose(0, 2, 1)) / np.float32(math.sqrt(dh))               # (cabeças, T, T)
            notas = np.where(futuro, np.float32(-np.inf), notas)
            y = (_softmax(notas) @ v).transpose(1, 0, 2).reshape(T, self.n_embd)         # junta as cabeças
            x = x + (y @ w[p + "atn_proj.w"] + w[p + "atn_proj.b"])
            h = _layer_norm(x, w[p + "ln2.w"], w[p + "ln2.b"])
            x = x + (_gelu(h @ w[p + "fc.w"] + w[p + "fc.b"]) @ w[p + "mlp_proj.w"] + w[p + "mlp_proj.b"])
        return _layer_norm(x, w["lnf.w"], w["lnf.b"]) @ w["head.w"]

    def notas(self, ids: List[int]) -> np.ndarray:
        """(vocab,): as notas da próxima palavra depois de `ids` (é a `logits_fn` do ia.gerar.Gerador)."""
        return self.notas_de_todas_as_posicoes(ids)[-1]
