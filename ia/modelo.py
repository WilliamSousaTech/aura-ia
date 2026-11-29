"""Transformer pequeno (só decodificador), escrito do zero em PyTorch. Pesos começam ALEATÓRIOS.

É a mesma ideia do GPT, em miniatura. Para explicar, são 5 peças, nesta ordem:

  1. EMBEDDING: cada token (palavra, hora, atividade...) vira um vetor de `n_embd` números; soma-se um vetor
     de POSIÇÃO (o modelo precisa saber a ordem).
  2. ATENÇÃO: cada posição olha para as posições anteriores e decide o quanto cada uma importa.
        atenção = softmax( Q·Kᵀ / √d ) · V      (com máscara: ninguém olha para o futuro)
     Q (pergunta), K (chave) e V (valor) são três projeções lineares do mesmo vetor. `n_head` cabeças fazem isso
     em paralelo, cada uma com um pedaço do vetor.
  3. MLP: duas camadas lineares com GELU no meio, aplicadas em cada posição.
  4. Cada camada (atenção + MLP) tem SOMA RESIDUAL (x + f(x)) e NORMALIZAÇÃO (LayerNorm). Repete-se `n_layer` vezes.
  5. SAÍDA: um vetor por posição vira uma nota (logit) para cada token do vocabulário; o softmax transforma as
     notas em probabilidades da PRÓXIMA palavra.

Treino: erro = entropia cruzada entre a probabilidade prevista e a palavra certa; `backward` calcula como cada
peso contribuiu para o erro; o otimizador (AdamW) ajusta os pesos um pouco. Repete-se milhares de vezes.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ia.pesos import nomes_dos_pesos  # noqa: F401  (o servidor usa o mesmo, sem PyTorch)


@dataclass(frozen=True)
class ConfigModelo:
    vocab_size: int
    block_size: int = 96
    n_layer: int = 3
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd precisa ser divisível por n_head")
        for nome in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd"):
            if getattr(self, nome) < 1:
                raise ValueError(f"{nome} precisa ser >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout precisa estar em [0, 1)")


class AtencaoCausal(nn.Module):
    def __init__(self, cfg: ConfigModelo) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.d_head = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)       # Q, K e V de uma vez
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop_atencao = nn.Dropout(cfg.dropout)
        self.drop_saida = nn.Dropout(cfg.dropout)
        permitido = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("permitido", permitido, persistent=False)   # triângulo inferior: só olha para trás

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # x: (B, T, C)
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)                  # cada um (B, T, C)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)   # (B, cabeças, T, d_head)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        notas = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)   # (B, cabeças, T, T)
        notas = notas.masked_fill(~self.permitido[:T, :T], float("-inf"))
        pesos = self.drop_atencao(F.softmax(notas, dim=-1))
        y = (pesos @ v).transpose(1, 2).contiguous().view(B, T, C)   # junta as cabeças
        return self.drop_saida(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: ConfigModelo) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.act = nn.GELU(approximate="tanh")                  # a mesma fórmula roda em NumPy no servidor
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(self.act(self.fc(x))))
