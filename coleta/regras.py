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


def categorias(temp_c: float, umid_pct: float, ldr_raw: int, cfg: dict) -> tuple[str, str, str]:
    """(temp_cat, umid_cat, luz_cat) a partir dos números e do config.yaml."""
    luz = 4095 - ldr_raw if cfg["luz"].get("invertido", False) else ldr_raw
    return (
        categorizar(temp_c, cfg["temperatura_c"]["limites"], TEMP_NOMES),
        categorizar(umid_pct, cfg["umidade_pct"]["limites"], UMID_NOMES),
        categorizar(luz, cfg["luz"]["limites"], LUZ_NOMES),
    )


_ADJ_TEMP = {"amena": "agradável", "quente": "quente", "muito_quente": "muito quente"}
_ADJ_UMID = {"seca": "seco", "confortavel": "com umidade confortável", "umida": "úmido"}
_ADJ_LUZ = {"baixa": "pouco iluminado", "media": "com luz moderada", "alta": "bem iluminado"}


def _juntar(partes: list[str]) -> str:
    return partes[0] if len(partes) == 1 else ", ".join(partes[:-1]) + " e " + partes[-1]


def acoes_recomendadas(temp_cat: str, umid_cat: str, luz_cat: str) -> list[str]:
    acoes: list[str] = []
    if temp_cat == "quente":
        acoes.append("ventilar o ambiente")
    elif temp_cat == "muito_quente":
        acoes.append("ligar o ventilador e beber água")
    if umid_cat == "seca" and "beber água" not in " ".join(acoes):
        acoes.append("beber água")
    if umid_cat == "umida":
        acoes.append("abrir uma janela")
    if luz_cat == "baixa":
        acoes.append("acender uma luz")
    if luz_cat == "alta" and temp_cat != "amena":
        acoes.append("fechar a cortina")
    return acoes


def sugerir_resposta(temp_cat: str, umid_cat: str, luz_cat: str, nivel: int, rng: random.Random) -> str:
    """Frase-modelo editável. O nível (1..5, escolhido por você no potenciômetro) define o tom."""
    descricao = "Ambiente " + _juntar([_ADJ_TEMP[temp_cat], _ADJ_UMID[umid_cat], _ADJ_LUZ[luz_cat]])
    lista = acoes_recomendadas(temp_cat, umid_cat, luz_cat)
    acoes = _juntar(lista) if lista else ""
    if nivel <= 2:
        return rng.choice([f"{descricao}. Está tudo bem.", f"{descricao}. Sem problemas por aqui."])
    if nivel == 3:
        if acoes:
            return rng.choice([f"{descricao}. Recomendo {acoes}.", f"{descricao}. Vale {acoes}."])
        return f"{descricao}. Vale acompanhar."
    if acoes:
        return rng.choice([f"Atenção: {descricao.lower()}. Recomendo {acoes} agora.",
                           f"Atenção: {descricao.lower()}. É hora de {acoes}."])
    return f"Atenção: {descricao.lower()}. Fique de olho."
