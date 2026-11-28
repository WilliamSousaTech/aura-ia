"""Regras de domínio: categorias dos sensores e sugestão de resposta. Sem I/O."""
from __future__ import annotations

import random

TEMP_NOMES = ("amena", "quente", "muito_quente")
UMID_NOMES = ("seca", "confortavel", "umida")
LUZ_NOMES = ("baixa", "media", "alta")


def categorizar(valor: float, limites: list[float], nomes: tuple[str, str, str]) -> str:
    """valor < limites[0] -> nomes[0] | valor < limites[1] -> nomes[1] | senão nomes[2]."""
    if len(limites) != 2 or limites[0] >= limites[1]:
        raise ValueError(f"limites inválidos: {limites}")
    if valor < limites[0]:
        return nomes[0]
    if valor < limites[1]:
        return nomes[1]
    return nomes[2]
