"""Texto <-> tokens. Lógica pura, sem dependência de PyTorch nem de framework web.

Dois lados, duas regras, de propósito:
- O que a PESSOA escreve é normalizado: minúsculo, sem acento, sem pontuação (o reconhecimento de voz e o
  teclado do celular erram acentos o tempo todo). "Tô com calor?" vira "to com calor".
- O que o MODELO escreve mantém o acento (é o que aparece na tela), em minúsculo, com a pontuação
  separada em tokens próprios. Ao mostrar, `juntar_resposta` cola a pontuação e põe as maiúsculas.

Os marcadores `<temp>` e `<umid>` são tokens únicos: o modelo os escreve e o servidor troca pelo valor medido.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List

from ia.contexto import MARCADORES

MAX_TOKENS_USUARIO = 12        # o que passar disso é cortado (o contexto do modelo é curto)
PONTUACAO = (",", ".", "!", "?", ":")
_SIGLAS = {"esp32": "ESP32", "dht11": "DHT11", "ldr": "LDR", "wi-fi": "Wi-Fi"}
_RE_RESPOSTA = re.compile(r"<temp>|<umid>|[a-zà-ÿ0-9]+(?:-[a-zà-ÿ0-9]+)*|[,.!?:]")
_RE_USUARIO = re.compile(r"[a-z0-9]+")


def normalizar_usuario(texto) -> str:
    """minúsculo, sem acento; qualquer coisa que não seja letra ou número vira espaço."""
    if not isinstance(texto, str):
        return ""
    sem_acento = "".join(c for c in unicodedata.normalize("NFKD", texto.lower()) if not unicodedata.combining(c))
    return " ".join(_RE_USUARIO.findall(sem_acento))


def tokens_usuario(texto, maximo: int = MAX_TOKENS_USUARIO) -> List[str]:
    """Palavras da pessoa, normalizadas, no máximo `maximo` (as primeiras)."""
    return normalizar_usuario(texto).split()[:maximo]


def tokens_resposta(texto) -> List[str]:
    """Tokens da resposta do modelo: palavras com acento, pontuação separada, marcadores inteiros."""
    if not isinstance(texto, str):
        return []
    return _RE_RESPOSTA.findall(texto.lower())
