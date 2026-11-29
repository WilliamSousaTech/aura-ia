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


def validar_gramatica(g, atividades: Sequence[str]) -> None:
    """Confere o arquivo da gramática; ValueError em português diz exatamente o que falta."""
    if not isinstance(g, dict) or not isinstance(g.get("usuario"), dict) or not isinstance(g.get("resposta"), dict):
        raise ValueError("gramática: faltam as seções 'usuario' e 'resposta'")
    u, r = g["usuario"], g["resposta"]
    for intencao in c.INTENCOES:
        if intencao != "relato":
            _lista_de_textos(u.get(intencao), f"usuario.{intencao}")
    _lista_de_textos(u.get("relato_padroes"), "usuario.relato_padroes")
    for p in u["relato_padroes"]:
        if "{x}" not in p:
            raise ValueError(f"gramática: padrão de relato sem {{x}}: {p!r}")
    if not isinstance(u.get("relato_atividades"), dict) or not u["relato_atividades"]:
        raise ValueError("gramática: 'usuario.relato_atividades' precisa ser um dicionário")
    for slug, formas in u["relato_atividades"].items():
        if slug not in atividades:
            raise ValueError(f"gramática: relato de atividade que não existe na rotina: {slug!r}")
        _lista_de_textos(formas, f"usuario.relato_atividades.{slug}")
    for chave in ("abertura_relato", "rotina_frase", "resumo", "conselho_frase", "tudo_certo", "sem_leitura",
                  "leitura_velha", "desconhecida", "temp_numero", "umid_numero"):
        _lista_de_textos(r.get(chave), f"resposta.{chave}")
    for chave, esperado in (("abertura_relato", "{esta}"), ("rotina_frase", "{esta}"), ("resumo", "{partes}"),
                            ("conselho_frase", "{acoes}")):
        for frase in r[chave]:
            if esperado not in frase:
                raise ValueError(f"gramática: 'resposta.{chave}' tem frase sem {esperado}: {frase!r}")
    for frase in r["temp_numero"]:
        if c.MARCADOR_TEMP not in frase:
            raise ValueError(f"gramática: 'temp_numero' sem {c.MARCADOR_TEMP}: {frase!r}")
    for frase in r["umid_numero"]:
        if c.MARCADOR_UMID not in frase:
            raise ValueError(f"gramática: 'umid_numero' sem {c.MARCADOR_UMID}: {frase!r}")
    for chave in ("saudacao_hora",):
        for parte in ("manha", "tarde", "noite"):
            _lista_de_textos((r.get(chave) or {}).get(parte), f"resposta.{chave}.{parte}")
    mapas = (("partes_temp", c.regras.TEMP_NOMES), ("partes_umid", c.regras.UMID_NOMES),
             ("partes_luz", c.regras.LUZ_NOMES))
    for chave, nomes in mapas:
        if not isinstance(r.get(chave), dict) or any(not isinstance(r[chave].get(n), str) for n in nomes):
            raise ValueError(f"gramática: 'resposta.{chave}' precisa ter texto para {list(nomes)}")
    for chave, nomes in (("temp_desc", c.regras.TEMP_NOMES), ("umid_desc", c.regras.UMID_NOMES),
                         ("luz_desc", c.regras.LUZ_NOMES)):
        for n in nomes:
            _lista_de_textos((r.get(chave) or {}).get(n), f"resposta.{chave}.{n}")
    for k in ("agua", "ventilar", "janela", "acender", "cortina"):
        _lista_de_textos((r.get("acao") or {}).get(k), f"resposta.acao.{k}")
    for k in ("temp", "umid", "luz"):
        _lista_de_textos((r.get("sem_variavel") or {}).get(k), f"resposta.sem_variavel.{k}")
    if not isinstance(r.get("esta"), dict) or not isinstance(r.get("grupo"), dict) or not isinstance(r.get("fecho"), dict):
        raise ValueError("gramática: faltam 'resposta.esta', 'resposta.grupo' ou 'resposta.fecho'")
    for slug in atividades:
        if not isinstance(r["esta"].get(slug), str):
            raise ValueError(f"gramática: falta 'resposta.esta.{slug}'")
        grupo = r["grupo"].get(slug)
        if grupo not in r["fecho"]:
            raise ValueError(f"gramática: 'resposta.grupo.{slug}' aponta para um fecho que não existe: {grupo!r}")
    for grupo, frases in r["fecho"].items():
        _lista_de_textos(frases, f"resposta.fecho.{grupo}")


def carregar_gramatica(atividades: Sequence[str], caminho=CAMINHO_GRAMATICA) -> dict:
    with open(caminho, encoding="utf-8") as f:
        g = yaml.safe_load(f)
    validar_gramatica(g, atividades)
    return g


# ======================================================================================
# Composição das frases (uma função por intenção)
# ======================================================================================
def _pick(rng: random.Random, lista: Sequence[str]) -> str:
    return lista[rng.randrange(len(lista))]


def _lista_pt(partes: Sequence[str]) -> str:
    if len(partes) == 1:
        return partes[0]
    return ", ".join(partes[:-1]) + " e " + partes[-1]


def _esta(g: dict, slug: str) -> str:
    return g["resposta"]["esta"].get(slug) or slug.replace("_", " ")


def _fecho(rng: random.Random, g: dict, slug: str) -> str:
    grupo = g["resposta"]["grupo"].get(slug, "livre")
    return _pick(rng, g["resposta"]["fecho"][grupo])


def _frase_acoes(rng: random.Random, g: dict, ids: Sequence[str]) -> str:
    """'Vale beber água e ventilar o ambiente.' ou 'Está tudo certo por aqui.'"""
    r = g["resposta"]
    if not ids:
        return _pick(rng, r["tudo_certo"])
    if len(ids) == 1:
        textos = [_pick(rng, r["acao"][ids[0]])]
    else:                                   # com duas ações usa a forma mais curta de cada uma
        textos = [min(r["acao"][i], key=len) for i in ids]
    return _pick(rng, r["conselho_frase"]).format(acoes=" e ".join(textos))


def _ids_gerais(ctx: c.Contexto) -> List[str]:
    ids: List[str] = []
    if ctx.umid_cat == "seca" or ctx.temp_cat == "muito_quente":
        ids.append("agua")
    if ctx.temp_cat in QUENTES:
        ids.append("ventilar")
    if ctx.umid_cat == "umida":
        ids.append("janela")
    if ctx.luz_cat == "baixa":
        ids.append("acender")
    if ctx.luz_cat == "alta" and ctx.temp_cat in QUENTES:
        ids.append("cortina")
    return ids[:2]


def _sem_dados(ctx: c.Contexto) -> bool:
    return ctx.sensor == "s_nd" or (ctx.temp_cat is None and ctx.umid_cat is None and ctx.luz_cat is None)


def _bloco_ambiente(rng: random.Random, g: dict, ctx: c.Contexto) -> List[str]:
    r = g["resposta"]
    if _sem_dados(ctx):
        return [_pick(rng, r["sem_leitura"])]
    partes = []
    if ctx.temp_cat:
        partes.append(r["partes_temp"][ctx.temp_cat])
    if ctx.umid_cat:
        partes.append(r["partes_umid"][ctx.umid_cat])
    if ctx.luz_cat:
        partes.append(r["partes_luz"][ctx.luz_cat])
    frases = [_pick(rng, r["resumo"]).format(partes=_lista_pt(partes))]
    if ctx.sensor == "s_velha":
        frases.append(_pick(rng, r["leitura_velha"]))
    return frases


def _bloco_variavel(rng: random.Random, g: dict, ctx: c.Contexto, tipo: str) -> List[str]:
    r = g["resposta"]
    cat = getattr(ctx, f"{tipo}_cat")
    if ctx.sensor == "s_nd":
        return [_pick(rng, r["sem_leitura"])]
    if cat is None:
        return [_pick(rng, r["sem_variavel"][tipo])]
    if tipo == "temp":
        frases = [_pick(rng, r["temp_numero"]), _pick(rng, r["temp_desc"][cat])]
        ids = {"amena": [], "quente": ["ventilar"], "muito_quente": ["ventilar", "agua"]}[cat]
    elif tipo == "umid":
        frases = [_pick(rng, r["umid_numero"]), _pick(rng, r["umid_desc"][cat])]
        ids = {"seca": ["agua"], "confortavel": [], "umida": ["janela"]}[cat]
    else:
        frases = [_pick(rng, r["luz_desc"][cat])]
        ids = {"baixa": ["acender"], "media": [], "alta": ["cortina"] if ctx.temp_cat in QUENTES else []}[cat]
    frases.append(_frase_acoes(rng, g, ids))
    if ctx.sensor == "s_velha":
        frases.append(_pick(rng, r["leitura_velha"]))
    return frases


def _saudacao_hora(rng: random.Random, g: dict, hora: int) -> str:
    parte = "manha" if hora < 12 else "tarde" if hora < 18 else "noite"
    return _pick(rng, g["resposta"]["saudacao_hora"][parte])


def compor_resposta(rng: random.Random, g: dict, intencao: str, ctx: c.Contexto, atividade: str) -> str:
    """Texto da resposta (com marcadores) para a intenção, o contexto e a atividade."""
    r = g["resposta"]
    esta = _esta(g, atividade)
    if intencao == "relato":
        frases = [_pick(rng, r["abertura_relato"]).format(esta=esta)] + _bloco_ambiente(rng, g, ctx)
        if not _sem_dados(ctx):
            frases.append(_frase_acoes(rng, g, _ids_gerais(ctx)))
        frases.append(_fecho(rng, g, atividade))
    elif intencao == "saudacao":
        frases = [_saudacao_hora(rng, g, ctx.hora), _pick(rng, r["rotina_frase"]).format(esta=esta)]
        frases += _bloco_ambiente(rng, g, ctx)
    elif intencao == "umidade":
        frases = _bloco_variavel(rng, g, ctx, "umid")
    elif intencao == "temperatura":
        frases = _bloco_variavel(rng, g, ctx, "temp")
    elif intencao == "luz":
        frases = _bloco_variavel(rng, g, ctx, "luz")
    elif intencao == "ambiente":
        frases = _bloco_ambiente(rng, g, ctx)
        if not _sem_dados(ctx):
            frases.append(_frase_acoes(rng, g, _ids_gerais(ctx)))
    elif intencao == "conselho":
        if _sem_dados(ctx):
            frases = [_pick(rng, r["sem_leitura"]), _pick(rng, r["rotina_frase"]).format(esta=esta)]
        else:
            frases = [_frase_acoes(rng, g, _ids_gerais(ctx)), _fecho(rng, g, atividade)]
    elif intencao == "rotina":
        frases = [_pick(rng, r["rotina_frase"]).format(esta=esta), _fecho(rng, g, atividade)]
    elif intencao == "desconhecida":
        frases = [_pick(rng, r["desconhecida"])]
    else:
        raise ValueError(f"intenção desconhecida: {intencao!r}")
    return " ".join(frases)


def compor_fala(rng: random.Random, g: dict, intencao: str, atividade: str) -> str:
    """O que a pessoa digitaria para essa intenção (já com um pouco de variação)."""
    u = g["usuario"]
    if intencao == "relato":
        texto = _pick(rng, u["relato_padroes"]).format(x=_pick(rng, u["relato_atividades"][atividade]))
    else:
        texto = _pick(rng, u[intencao])
        if intencao != "saudacao" and rng.random() < 0.12:
            texto = "oi " + texto
        if rng.random() < 0.08 and "agora" not in texto.split():
            texto += " agora"
    return texto


# ======================================================================================
# Exemplos e corpus
# ======================================================================================
def _atividade_do_momento(rotina: ro.Rotina, relatos: Sequence[Tuple[int, str]], dt_local: datetime,
                          ts: Optional[int]) -> str:
    avisos = [(t, a) for t, a in relatos if ts is not None and t <= ts]
    return ro.atividade_efetiva(rotina, avisos, dt_local)[0]


def _escolher_intencao(rng: random.Random) -> str:
    x, acumulado = rng.random(), 0.0
    for nome, peso in PESOS_INTENCAO.items():
        acumulado += peso
        if x < acumulado:
            return nome
    return "desconhecida"
