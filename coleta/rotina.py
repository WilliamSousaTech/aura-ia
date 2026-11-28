"""Rotina semanal e atividade atual: lógica pura, sem rede, sem relógio escondido.

Toda função recebe o instante (`dt`) como parâmetro; quem chama decide se é `datetime.now(FUSO_LOCAL)`
ou um instante qualquer. Por isso tudo aqui é testável sem esperar o relógio.

A rotina fica em `rotina.yaml` (blocos por dia da semana). Os avisos que o usuário dá na página
("estou na academia") entram como lista de (ts_utc, atividade). Regras da atividade atual:
  1. Vale o último aviso, se (a) não tem mais que `aviso_validade_h` horas e (b) nenhum bloco da rotina
     COMEÇOU depois dele. Ex.: aviso "estudo" às 11h30 deixa de valer às 13h, quando começa "se_arrumar".
  2. Senão vale o bloco da rotina que cobre o horário.
  3. Senão é "livre".
Fim de bloco não cancela aviso, só início de bloco.

Horários no YAML SEMPRE entre aspas ("13:30"): sem aspas o YAML lê 13:30 como o número 810.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import yaml

# Fortaleza não tem horário de verão: deslocamento fixo (mesmo valor de baixar_firebase.FUSO_LOCAL).
FUSO_LOCAL = timezone(timedelta(hours=-3), "UTC-3")
DIAS = ("seg", "ter", "qua", "qui", "sex", "sab", "dom")   # índice = datetime.weekday()
MIN_DIA = 24 * 60
ATIVIDADE_LIVRE = "livre"
ORIGEM_AVISO, ORIGEM_ROTINA, ORIGEM_LIVRE = "aviso", "rotina", "livre"
CAMINHO_PADRAO = "rotina.yaml"

_ALIAS_DIAS = {"sáb": "sab"}
_SLUG = re.compile(r"^[a-z0-9_]+$")
_HORA = re.compile(r"^(\d{1,2}):(\d{2})$")


@dataclass(frozen=True)
class Bloco:
    dia: int           # 0 = segunda ... 6 = domingo
    inicio_min: int    # minutos desde 00:00 (inclusivo)
    fim_min: int       # exclusivo; 1440 = meia-noite
    atividade: str


@dataclass(frozen=True)
class Rotina:
    blocos: Tuple[Bloco, ...]
    aviso_validade_h: float = 4.0


# ======================================================================================
# Leitura e validação da configuração
# ======================================================================================
def _um_dia(token: str) -> int:
    t = token.strip().lower()
    t = _ALIAS_DIAS.get(t, t)
    if t not in DIAS:
        raise ValueError(f"dia inválido: {token!r} (use {', '.join(DIAS)})")
    return DIAS.index(t)


def parse_dias(valor) -> List[int]:
    """'seg-sex', 'sab,dom', 'sab-seg' (dá a volta na semana) ou uma lista disso -> [0..6] ordenado, sem repetir."""
    if isinstance(valor, str):
        partes = [valor]
    elif isinstance(valor, (list, tuple)):
        partes = list(valor)
    else:
        raise ValueError("'dias' deve ser texto (ex.: \"seg-sex\") ou uma lista")
    dias: List[int] = []
    for parte in partes:
        if not isinstance(parte, str):
            raise ValueError(f"'dias' tem um item que não é texto: {parte!r}")
        for item in parte.split(","):
            item = item.strip()
            if not item:
                continue
            if "-" in item:
                primeiro, ultimo = (_um_dia(x) for x in item.split("-", 1))
                i = primeiro
                while True:
                    dias.append(i)
                    if i == ultimo:
                        break
                    i = (i + 1) % 7
            else:
                dias.append(_um_dia(item))
    if not dias:
        raise ValueError("'dias' está vazio")
    return sorted(set(dias))


def parse_hora(valor, permitir_24: bool = False) -> int:
    """'13:30' -> 810. Só aceita texto: o YAML sem aspas vira número e daria horário errado em silêncio."""
    if not isinstance(valor, str):
        raise ValueError(f"horário {valor!r} não é texto: escreva entre aspas, por exemplo \"13:30\"")
    m = _HORA.match(valor.strip())
    if not m:
        raise ValueError(f"horário inválido: {valor!r} (use HH:MM)")
    h, mi = int(m.group(1)), int(m.group(2))
    if mi > 59 or h > 24 or (h == 24 and not (permitir_24 and mi == 0)):
        raise ValueError(f"horário fora do intervalo: {valor!r}")
    return h * 60 + mi
