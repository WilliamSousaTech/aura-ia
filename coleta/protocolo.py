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


def parse_linha(linha: str) -> Leitura | None:
    """Devolve a Leitura, None para linhas que não são dados, ou levanta ProtocoloInvalido."""
    linha = linha.strip()
    if len(linha) < 2 or linha[0] not in ("D", "B") or linha[1] != ",":
        return None
    campos = linha.split(",")
    if len(campos) != 8:
        raise ProtocoloInvalido(f"esperava 8 campos, veio {len(campos)}: {linha!r}")
    try:
        leitura = Leitura(
            tipo=campos[0],
            ms=int(campos[1]),
            temp_c=_float_ou_none(campos[2]),
            umid_pct=_float_ou_none(campos[3]),
            ldr_raw=int(campos[4]),
            pot_raw=int(campos[5]),
            nivel=int(campos[6]),
            ir_obstaculo=int(campos[7]),
        )
    except ValueError as erro:
        raise ProtocoloInvalido(f"número inválido em {linha!r}: {erro}") from erro
    if not (0 <= leitura.ldr_raw <= 4095 and 0 <= leitura.pot_raw <= 4095):
        raise ProtocoloInvalido(f"ADC fora de 0..4095: {linha!r}")
    if not 1 <= leitura.nivel <= 5:
        raise ProtocoloInvalido(f"nivel fora de 1..5: {linha!r}")
    if leitura.ir_obstaculo not in (0, 1) or leitura.ms < 0:
        raise ProtocoloInvalido(f"ir ou ms inválido: {linha!r}")
    return leitura
