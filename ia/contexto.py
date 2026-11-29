"""Contexto do modelo: transforma dia, hora e sensores nos tokens que o Transformer lê. Lógica pura.

O modelo NÃO recebe números soltos. Ele recebe 6 tokens de contexto, sempre na mesma ordem:

    d_qua  h10  s_ok  t_amena  u_confortavel  l_media
    dia    hora sensor temperatura umidade     luz

- `d_*`: dia da semana (7 tokens). `h*`: hora cheia 00..23 (24 tokens).
- `s_*`: estado do sensor: `s_ok` (leitura de até 3 min), `s_velha` (até 30 min) ou `s_nd` (sem leitura útil).
- `t_*`, `u_*`, `l_*`: faixas calculadas com os limites do config.yaml (os mesmos de coleta/regras.py).
  Sem leitura útil elas viram `t_nd`, `u_nd`, `l_nd`: o modelo aprende a dizer "não tenho leitura recente".
- Os números exatos (29,4 °C, 40,2 %) ficam FORA do modelo: ele escreve só os marcadores `<temp>` e
  `<umid>`, e o servidor troca pelo valor medido. Assim o modelo nunca inventa um valor de sensor.

Nada aqui lê arquivo, rede ou relógio: quem chama entrega os valores.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Optional, Tuple

from coleta import regras
from coleta import rotina as ro

LEITURA_VELHA_S = 180          # acima disso: s_velha (mesmo valor de servidor/respostas_regras.py)
LEITURA_MUITO_VELHA_S = 1800   # acima disso: s_nd (sem números)

DIAS = ro.DIAS
DIA_TOKENS = tuple(f"d_{d}" for d in DIAS)
HORA_TOKENS = tuple(f"h{h:02d}" for h in range(24))
SENSOR_TOKENS = ("s_ok", "s_velha", "s_nd")
TEMP_TOKENS = tuple(f"t_{n}" for n in regras.TEMP_NOMES) + ("t_nd",)
UMID_TOKENS = tuple(f"u_{n}" for n in regras.UMID_NOMES) + ("u_nd",)
LUZ_TOKENS = tuple(f"l_{n}" for n in regras.LUZ_NOMES) + ("l_nd",)

# O que a pessoa quis dizer. O modelo gera esse token ANTES da atividade e da resposta.
INTENCOES = ("relato", "saudacao", "umidade", "temperatura", "luz", "ambiente", "conselho", "rotina", "desconhecida")
INTENCAO_TOKENS = tuple(f"i_{i}" for i in INTENCOES)

MARCADOR_TEMP = "<temp>"
MARCADOR_UMID = "<umid>"
MARCADORES = (MARCADOR_TEMP, MARCADOR_UMID)

TOKENS_CONTEXTO = DIA_TOKENS + HORA_TOKENS + SENSOR_TOKENS + TEMP_TOKENS + UMID_TOKENS + LUZ_TOKENS


def token_atividade(slug: str) -> str:
    return f"a_{slug}"


def slug_da_atividade(token: str) -> str:
    if not token.startswith("a_"):
        raise ValueError(f"token de atividade inválido: {token!r}")
    return token[2:]


def token_intencao(nome: str) -> str:
    if nome not in INTENCOES:
        raise ValueError(f"intenção desconhecida: {nome!r}")
    return f"i_{nome}"
