"""Gerador do texto de treino. Lógica pura (sem PyTorch, sem rede).

O que entra e o que sai:
  - as LEITURAS REAIS do ESP32 (data/raw/leituras.csv) decidem os contextos: quando e com que sensores;
  - a ROTINA (rotina.yaml) e, se existirem, os RELATOS reais ("estou estudando") decidem a atividade;
  - a GRAMÁTICA (ia/gramatica.yaml, editável) fornece as frases: como a pessoa fala e como o assistente responde.
O gerador combina essas três coisas em milhares de exemplos "contexto + fala -> intenção + atividade + resposta".
O modelo nunca vê a gramática: vê só os exemplos e aprende a probabilidade da próxima palavra.

Anti-vazamento: a divisão é CRONOLÓGICA, pelo tempo das leituras (começo -> treino, meio -> validação, fim ->
teste). Nada é sorteado entre partes. Exemplos de "cobertura" (horários sorteados na semana toda, para o
modelo ver todos os dias e horas) entram SÓ no treino. A degradação do sensor (sem leitura, leitura velha) é
simulada para ensinar o modelo a não inventar números; isso é dito no relatório do treino.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import random
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

from coleta import rotina as ro
from ia import contexto as c
from ia import sequencia as sq
from ia import texto as tx
from servidor import estado as es

CAMINHO_GRAMATICA = Path(__file__).with_name("gramatica.yaml")
PARTES = ("treino", "validacao", "teste")
PESOS_INTENCAO = {"relato": 0.20, "saudacao": 0.10, "umidade": 0.15, "temperatura": 0.15, "luz": 0.08,
                  "ambiente": 0.12, "conselho": 0.08, "rotina": 0.08, "desconhecida": 0.04}
P_SEM_LEITURA, P_LEITURA_VELHA = 0.08, 0.05     # parte dos exemplos com sensor degradado (simulado)
JANELA_RELATO_S = 300                           # leitura usada num relato real: a mais próxima, até 5 min
SEGUNDA_DE_REFERENCIA = date(2026, 1, 5)        # uma segunda-feira, só para montar dia/hora de cobertura
QUENTES = ("quente", "muito_quente")


@dataclass(frozen=True)
class Exemplo:
    ts: Optional[int]                 # instante da leitura usada (None nos de cobertura)
    contexto: Tuple[str, ...]         # 6 tokens (dia, hora, sensor, faixas)
    usuario: Tuple[str, ...]          # o que a pessoa disse
    intencao: str                     # nome da intenção (sem o prefixo i_)
    atividade: str                    # slug da atividade
    resposta: Tuple[str, ...]         # tokens da resposta
    origem: str                       # "real" | "cobertura" | "relato"

    def sequencia(self) -> Tuple[List[str], int]:
        return sq.sequencia_completa(self.contexto, self.usuario, self.intencao, self.atividade, self.resposta)

    def como_texto(self) -> Dict[str, str]:
        return {"contexto": " ".join(self.contexto), "usuario": " ".join(self.usuario), "intencao": self.intencao,
                "atividade": self.atividade, "resposta": tx.juntar_resposta(self.resposta), "origem": self.origem}


# ======================================================================================
# Gramática
# ======================================================================================
def atividades_do_modelo(rotina: ro.Rotina) -> Tuple[str, ...]:
    """Todas as atividades que o modelo pode dizer: botões padrão + as da rotina + 'livre'."""
    nomes = list(es.atividades_validas(rotina))
    if ro.ATIVIDADE_LIVRE not in nomes:
        nomes.append(ro.ATIVIDADE_LIVRE)
    return tuple(nomes)


def _lista_de_textos(valor, onde: str) -> None:
    if not isinstance(valor, list) or not valor or not all(isinstance(x, str) and x.strip() for x in valor):
        raise ValueError(f"gramática: '{onde}' precisa ser uma lista não vazia de textos")
