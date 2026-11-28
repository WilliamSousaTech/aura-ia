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


def idade_s(ts, agora: datetime) -> Optional[int]:
    """Segundos desde a leitura (>= 0). None se o ts for inválido."""
    t = _numero(ts)
    if t is None:
        return None
    return max(0, int(agora.timestamp() - t))


def montar_leitura(leitura, agora: datetime, cfg: dict) -> Optional[dict]:
    """Dicionário da leitura para a página, ou None se ainda não chegou nenhuma."""
    if leitura is None:
        return None
    _exigir_fuso(agora)
    temp, umid = _numero(leitura.temp_c), _numero(leitura.umid_pct)
    ldr, ts = _numero(leitura.ldr), _numero(leitura.ts)
    return {
        "ts": int(ts) if ts is not None else None,
        "temp_c": round(temp, 1) if temp is not None else None,
        "umid_pct": round(umid, 1) if umid is not None else None,
        "ldr": int(ldr) if ldr is not None else None,
        "ha_segundos": idade_s(ts, agora),
        "luz_texto": LUZ_TEXTO[categoria_luz(ldr, cfg)] if ldr is not None else None,
        "incerteza": dict(INCERTEZA_SENSOR),
    }


def _hhmm(minutos: int) -> str:
    return f"{minutos // 60:02d}:{minutos % 60:02d}"   # 1440 vira "24:00" (a página espera isso)


def linha_do_dia(rotina: ro.Rotina, agora: datetime) -> List[dict]:
    """Blocos da rotina do dia de `agora`, em ordem, juntando blocos colados da mesma atividade."""
    _exigir_fuso(agora)
    dia = agora.astimezone(ro.FUSO_LOCAL).weekday()
    faixas: List[list] = []   # [inicio_min, fim_min, atividade]
    for b in sorted((b for b in rotina.blocos if b.dia == dia), key=lambda b: b.inicio_min):
        if faixas and faixas[-1][1] == b.inicio_min and faixas[-1][2] == b.atividade:
            faixas[-1][1] = b.fim_min
        else:
            faixas.append([b.inicio_min, b.fim_min, b.atividade])
    return [{"inicio": _hhmm(i), "fim": _hhmm(f), "atividade": a} for i, f, a in faixas]


def atividades_validas(rotina: ro.Rotina) -> Tuple[str, ...]:
    """Atividades que um aviso pode ter: os botões padrão mais as que aparecem na rotina."""
    nomes = list(ATIVIDADES_PADRAO)
    for b in rotina.blocos:
        if b.atividade not in nomes:
            nomes.append(b.atividade)
    return tuple(nomes)


def montar_estado(
    leitura,
    rotina: ro.Rotina,
    avisos: Iterable[Tuple[int, str]],
    agora: datetime,
    cfg: dict,
) -> dict:
    """Corpo completo de GET /estado."""
    _exigir_fuso(agora)
    return {
        "leitura": montar_leitura(leitura, agora, cfg),
        "contexto": ro.contexto_rotina(rotina, avisos, agora),
        "linha_do_dia": linha_do_dia(rotina, agora),
        "atividades": list(ATIVIDADES_PADRAO),
        "aviso": AVISO_MATURIDADE,
    }
