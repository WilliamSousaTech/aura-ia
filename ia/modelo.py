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


class Bloco(nn.Module):
    def __init__(self, cfg: ConfigModelo) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.atencao = AtencaoCausal(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.atencao(self.ln1(x))     # soma residual
        return x + self.mlp(self.ln2(x))


class TransformerPequeno(nn.Module):
    def __init__(self, cfg: ConfigModelo) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)     # token -> vetor
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)     # posição -> vetor
        self.drop = nn.Dropout(cfg.dropout)
        self.blocos = nn.ModuleList(Bloco(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.apply(self._iniciar)
        for nome, p in self.named_parameters():                 # camadas que somam no resíduo começam menores
            if nome.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _iniciar(modulo: nn.Module) -> None:
        if isinstance(modulo, nn.Linear):
            nn.init.normal_(modulo.weight, mean=0.0, std=0.02)
            if modulo.bias is not None:
                nn.init.zeros_(modulo.bias)
        elif isinstance(modulo, nn.Embedding):
            nn.init.normal_(modulo.weight, mean=0.0, std=0.02)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, T) inteiros (long). Devolve as notas (logits) (B, T, vocab) da próxima palavra em cada posição."""
        if ids.dtype != torch.long:
            raise TypeError(f"ids precisa ser torch.long, veio {ids.dtype}")
        B, T = ids.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequência de {T} tokens passa do máximo {self.cfg.block_size}")
        posicoes = torch.arange(T, device=ids.device)
        x = self.drop(self.wte(ids) + self.wpe(posicoes))
        for bloco in self.blocos:
            x = bloco(x)
        return self.lm_head(self.ln_f(x))


def perda_mascarada(logits: torch.Tensor, alvos: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
    """Entropia cruzada média SÓ nas posições com máscara 1 (a saída do modelo; o contexto não conta).

    logits (B, T, V); alvos (B, T) long; mascara (B, T) com 0/1. Sem nenhuma posição marcada, levanta ValueError.
    """
    if mascara.sum() <= 0:
        raise ValueError("nenhuma posição de saída marcada: a perda não tem o que medir")
    B, T, V = logits.shape
    por_posicao = F.cross_entropy(logits.reshape(B * T, V), alvos.reshape(B * T), reduction="none").view(B, T)
    return (por_posicao * mascara).sum() / mascara.sum()


def contar_parametros(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters())


def pesos_para_numpy(modelo: TransformerPequeno) -> Dict[str, np.ndarray]:
    """Pesos em float32 no formato de `x @ W + b` (as matrizes do PyTorch vêm transpostas)."""
    def a(t: torch.Tensor, transpor: bool = False) -> np.ndarray:
        arr = t.detach().cpu().numpy().astype(np.float32)
        return np.ascontiguousarray(arr.T if transpor else arr)

    saida = {"wte": a(modelo.wte.weight), "wpe": a(modelo.wpe.weight)}
    for i, b in enumerate(modelo.blocos):
        p = f"b{i}."
        saida.update({
            p + "ln1.w": a(b.ln1.weight), p + "ln1.b": a(b.ln1.bias),
            p + "qkv.w": a(b.atencao.qkv.weight, True), p + "qkv.b": a(b.atencao.qkv.bias),
            p + "atn_proj.w": a(b.atencao.proj.weight, True), p + "atn_proj.b": a(b.atencao.proj.bias),
            p + "ln2.w": a(b.ln2.weight), p + "ln2.b": a(b.ln2.bias),
            p + "fc.w": a(b.mlp.fc.weight, True), p + "fc.b": a(b.mlp.fc.bias),
            p + "mlp_proj.w": a(b.mlp.proj.weight, True), p + "mlp_proj.b": a(b.mlp.proj.bias),
        })
    saida.update({"lnf.w": a(modelo.ln_f.weight), "lnf.b": a(modelo.ln_f.bias), "head.w": a(modelo.lm_head.weight, True)})
    return saida


def exportar_npz(modelo: TransformerPequeno, caminho) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    np.savez(caminho, **pesos_para_numpy(modelo))


def config_como_dict(cfg: ConfigModelo) -> dict:
    return asdict(cfg)
