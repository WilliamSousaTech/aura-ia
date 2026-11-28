"""Monta o JSON de GET /estado. Lógica pura: sem rede, sem relógio escondido, sem framework web.

Quem chama (servidor/app.py) fornece a última leitura, a rotina, os avisos, o config.yaml já carregado
e o instante `agora` COM fuso horário. O formato de saída é o "Contrato da API" do README.

Decisões:
- `agora` sem fuso levanta ValueError: aqui o servidor usa `datetime.now(FUSO_LOCAL)`; um datetime sem
  fuso viraria "hora local" em silêncio (coleta/rotina.py faz isso) e esconderia um bug de relógio.
- Campos da leitura ausentes ou inválidos (None, NaN, infinito) viram `null`: JSON estrito não aceita NaN.
- Relógio do ESP32 adiantado (ts no futuro) dá `ha_segundos = 0`, nunca negativo.
- O texto da luz usa o mesmo limiar e a mesma inversão de coleta/regras.py (há um teste que compara os dois).
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Iterable, List, Optional, Tuple

from coleta import regras
from coleta import rotina as ro

# Botões "Estou ..." da página. São nomes genéricos de propósito (privacidade: nada de dado sensível).
ATIVIDADES_PADRAO: Tuple[str, ...] = (
    "trabalho", "faculdade", "academia", "estudo", "projeto", "freela", "descanso", "dormir", "compromisso",
)
# Erro típico do DHT11 (os mesmos valores comentados em config.yaml).
INCERTEZA_SENSOR = {"temp_c": 2.0, "umid_pct": 5.0}
AVISO_MATURIDADE = (
    "Protótipo de estudante em calibração: o DHT11 pode errar cerca de 2 °C e 5 % de umidade, "
    "e o sensor de luz é simples. Não é medição oficial nem conselho de saúde."
)
LUZ_TEXTO = {"baixa": "baixa", "media": "média", "alta": "alta"}


def _numero(valor) -> Optional[float]:
    """float finito ou None. Rejeita bool (True seria 1.0), texto, None, NaN e infinito."""
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return None
    v = float(valor)
    return v if math.isfinite(v) else None


def _exigir_fuso(agora) -> None:
    if not isinstance(agora, datetime) or agora.tzinfo is None or agora.utcoffset() is None:
        raise ValueError("`agora` precisa ser um datetime com fuso horário (ex.: datetime.now(FUSO_LOCAL))")


def categoria_luz(ldr: float, cfg: dict) -> str:
    """'baixa' | 'media' | 'alta', com a mesma regra de regras.categorias (inclusive `invertido`)."""
    luz = 4095 - ldr if cfg["luz"].get("invertido", False) else ldr
    return regras.categorizar(luz, cfg["luz"]["limites"], regras.LUZ_NOMES)
