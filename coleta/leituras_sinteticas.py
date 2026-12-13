"""Leituras SIMULADAS do quarto (temperatura, umidade e luz), para treinar a Aura sem os CSVs do ESP32.

Os CSVs brutos ficam só no computador do autor (DVC sem remoto), porque revelam a rotina de uma pessoa. Para que
qualquer um consiga refazer o treino do zero (por exemplo, o professor no Google Colab), este módulo gera uma série
de leituras no MESMO formato do Firebase, uma por minuto, com padrões plausíveis de um quarto em Teresina:

  - temperatura: ciclo do dia (mais quente à tarde, mais fresca de madrugada), entre ~27 °C e ~37 °C, com períodos
    de ar-condicionado ligado (~24 °C a 26 °C) para o modelo também ver a faixa "amena";
  - umidade: anda ao contrário da temperatura (~25 % a ~80 %), com dias mais secos e dias mais úmidos;
  - luz (LDR, 0 a 4095): alta de dia, baixa de madrugada e lâmpada acesa em parte das noites;
  - alguns buracos de conexão (minutos sem leitura), como na vida real.

O texto das conversas continua vindo da gramática (ia/gramatica.yaml); as leituras só alimentam as FAIXAS de
contexto (t_quente, u_confortavel, l_media...), nunca números escritos pelo modelo.
Tudo é determinístico: a mesma semente gera exatamente as mesmas leituras.
"""
from __future__ import annotations

import math
import random
from datetime import datetime
from typing import List

from coleta import rotina as ro
from coleta.baixar_firebase import Leitura

INICIO_PADRAO = datetime(2026, 11, 23, 0, 0, tzinfo=ro.FUSO_LOCAL)   # uma segunda-feira
DIAS_PADRAO = 14
PASSO_S = 60
P_BURACO = 0.002          # chance, a cada minuto, de começar um buraco de conexão
BURACO_MIN, BURACO_MAX = 3, 40   # duração do buraco, em minutos


def _temperatura(rng: random.Random, hora: float, base_dia: float, ar_ligado: bool) -> float:
    ciclo = math.cos(2 * math.pi * (hora - 15.0) / 24.0)        # máximo às 15h, mínimo às 3h
    t = base_dia + 4.0 * ciclo + rng.gauss(0, 0.35)
    if ar_ligado:
        t = 25.0 + rng.gauss(0, 0.6)
    return round(min(max(t, 18.0), 42.0), 1)


def _umidade(rng: random.Random, temp: float, base_umid: float) -> float:
    u = base_umid - 2.6 * (temp - 31.0) + rng.gauss(0, 2.5)
    return round(min(max(u, 25.0), 85.0), 1)


def _luz(rng: random.Random, hora: float, lampada: bool) -> int:
    if 6.0 <= hora < 18.0:
        sol = math.sin(math.pi * (hora - 6.0) / 12.0)            # 0 no amanhecer, 1 ao meio-dia
        valor = 900 + 2900 * sol + rng.gauss(0, 120)
    elif lampada and (18.0 <= hora < 23.5):
        valor = 1900 + rng.gauss(0, 150)
    else:
        valor = 150 + rng.gauss(0, 60)
    return int(min(max(round(valor), 0), 4095))


def gerar(inicio: datetime = INICIO_PADRAO, dias: int = DIAS_PADRAO, semente: int = 42) -> List[Leitura]:
    """Uma leitura por minuto durante `dias` dias a partir de `inicio` (datetime com fuso), em ordem de tempo."""
    if inicio.tzinfo is None:
        raise ValueError("inicio precisa ter fuso horário")
    if not (1 <= int(dias) <= 120):
        raise ValueError(f"dias fora do intervalo 1..120: {dias}")
    rng = random.Random(f"{semente}:leituras_sinteticas")
    t0 = int(inicio.timestamp())
    leituras: List[Leitura] = []
    buraco_ate = -1
    for d in range(int(dias)):
        base_dia = rng.uniform(31.0, 33.5)                        # dias mais quentes e mais frescos
        ar_inicio = rng.choice((None, None, 13.5, 21.0, 22.5))     # em parte dos dias o ar fica ligado por umas horas
        ar_fim = None if ar_inicio is None else ar_inicio + rng.uniform(1.5, 4.0)
        lampada = rng.random() < 0.7
        base_umid = rng.uniform(40.0, 62.0)                       # dias secos (sem chuva) e dias mais úmidos
        for m in range(24 * 60):
            ts = t0 + (d * 24 * 60 + m) * PASSO_S
            if ts <= buraco_ate:
                continue
            if rng.random() < P_BURACO:
                buraco_ate = ts + rng.randint(BURACO_MIN, BURACO_MAX) * PASSO_S
                continue
            hora = datetime.fromtimestamp(ts, ro.FUSO_LOCAL)
            h = hora.hour + hora.minute / 60.0
            ar = ar_inicio is not None and ar_inicio <= h < ar_fim
            temp = _temperatura(rng, h, base_dia, ar)
            leituras.append(Leitura(ts, temp, _umidade(rng, temp, base_umid), _luz(rng, h, lampada)))
    return leituras
