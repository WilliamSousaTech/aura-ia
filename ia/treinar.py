"""Treino do Transformer pequeno, na CPU. Uso (na pasta do projeto):

    python -m ia.treinar                      # lê data/raw/leituras.csv e grava a pasta modelo/
    python -m ia.treinar --passos 300         # teste rápido

Passo a passo (é isto que você explica):
  1. Lê as leituras reais e monta o texto de treino (ia/gerador_corpus.py), dividido por TEMPO.
  2. Cria o vocabulário SÓ com o conjunto de treino e transforma tudo em números.
  3. Repete milhares de vezes:  forward (o modelo prevê) -> loss (mede o erro) -> backward (quem errou) -> step (corrige).
  4. A cada 200 passos mede o erro na VALIDAÇÃO e guarda a melhor versão (parada antecipada contra decorar).
  5. No fim mede UMA vez no TESTE (que ficou congelado) e compara com baselines simples.
  6. Grava os pesos em .npz (o servidor roda sem PyTorch), o vocabulário e o relatório.

A perda só conta a SAÍDA do modelo (intenção, atividade e resposta); o contexto sempre vem pronto.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from coleta import rotina as ro
from ia import contexto as c
from ia import gerador_corpus as gc
from ia import modelo as mdl
from ia import sequencia as sq
from ia import texto as tx
from ia.gerar import Gerador
from ia.vocab import Vocabulario, construir_vocabulario

PASTA_PADRAO = "modelo"
VERSAO_MODELO = 1
AVISO_PROTOTIPO = ("Protótipo de estudante em calibração. O texto de treino vem de uma gramática escrita pelos autores "
                   "e das leituras reais do ESP32; o modelo não foi validado por especialista.")


# ======================================================================================
# Dados -> tensores
# ======================================================================================
def codificar_conjunto(exemplos: Sequence[gc.Exemplo], vocab: Vocabulario) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(ids, mascara, inicios).  ids: (N, L) long com <pad> no fim; mascara: (N, L) 1.0 onde o token é SAÍDA do modelo;
    inicios: (N,) índice do primeiro token de saída (a intenção)."""
    if not exemplos:
        raise ValueError("conjunto sem exemplos")
    sequencias = [e.sequencia() for e in exemplos]
    L = max(len(s) for s, _ in sequencias)
    ids = torch.full((len(sequencias), L), vocab.pad, dtype=torch.long)
    mascara = torch.zeros((len(sequencias), L), dtype=torch.float32)
    inicios = torch.zeros(len(sequencias), dtype=torch.long)
    for i, (seq, ini) in enumerate(sequencias):
        ids[i, :len(seq)] = torch.tensor(vocab.codificar(seq), dtype=torch.long)
        mascara[i, ini:len(seq)] = 1.0
        inicios[i] = ini
    return ids, mascara, inicios


def lr_no_passo(passo: int, passos: int, lr: float, aquecimento: int = 100, piso: float = 0.1) -> float:
    """Aquecimento linear e depois queda em cosseno até `piso * lr`."""
    if passo < aquecimento:
        return lr * (passo + 1) / aquecimento
    progresso = min(1.0, (passo - aquecimento) / max(1, passos - aquecimento))
    return lr * (piso + (1 - piso) * 0.5 * (1 + math.cos(math.pi * progresso)))


@torch.no_grad()
def perda_media(modelo: mdl.TransformerPequeno, dados, lote: int = 256) -> float:
    """Erro médio por token de SAÍDA (modo avaliação: sem dropout)."""
    ids, mascara, _ = dados
    modelo.eval()
    total, contagem = 0.0, 0.0
    for i in range(0, ids.shape[0], lote):
        x, m = ids[i:i + lote], mascara[i:i + lote]
        logits = modelo(x[:, :-1])
        alvo, mm = x[:, 1:], m[:, 1:]
        por_token = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), alvo.reshape(-1),
                                                      reduction="none").view_as(alvo)
        total += float((por_token * mm).sum())
        contagem += float(mm.sum())
    return total / contagem
