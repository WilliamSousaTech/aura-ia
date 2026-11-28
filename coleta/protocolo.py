"""Protocolo ESP32 -> PC: uma linha de texto por mensagem. Sem I/O, só parsing e validação.

Formato (8 campos separados por vírgula):
    <tipo>,<ms>,<temp_c>,<umid_pct>,<ldr_raw>,<pot_raw>,<nivel>,<ir>
    tipo: "D" = telemetria periódica | "B" = botão apertado (pede para salvar uma amostra)
    temp_c / umid_pct: "nan" quando o DHT11 falha
    ldr_raw, pot_raw: 0..4095 (ADC de 12 bits) | nivel: 1..5 | ir: 1 = obstáculo detectado
Linhas que não começam com "D," ou "B," (comentários "# ...", log de boot, ruído) são ignoradas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


class ProtocoloInvalido(ValueError):
    """Linha que parece de dados (D, ou B,) mas está malformada ou fora de faixa."""


@dataclass(frozen=True)
class Leitura:
    tipo: str
    ms: int
    temp_c: float | None
    umid_pct: float | None
    ldr_raw: int
    pot_raw: int
    nivel: int
    ir_obstaculo: int

    @property
    def dht_ok(self) -> bool:
        return self.temp_c is not None and self.umid_pct is not None


def _float_ou_none(texto: str) -> float | None:
    valor = float(texto)
    return valor if math.isfinite(valor) else None
