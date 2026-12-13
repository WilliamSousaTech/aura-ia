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
# v1.1: mais exemplos de "o que tenho hoje" (semana), de planos e de perguntas fora do assunto (soma = 1).
PESOS_INTENCAO = {"relato": 0.13, "saudacao": 0.06, "umidade": 0.05, "temperatura": 0.05, "luz": 0.05,
                  "ambiente": 0.05, "conselho": 0.05, "rotina": 0.05, "agenda": 0.05, "outro_momento": 0.04,
                  "comentario": 0.03, "ajuda": 0.04, "desconhecida": 0.09,
                  "plano": 0.07, "ensinar": 0.05, "semana": 0.09, "perguntar_fato": 0.05}
MEMORIA = ("plano", "ensinar", "semana", "perguntar_fato")      # intenções que usam a FICHA
P_UNK_NOME = 0.35            # no treino, nomes/lugares viram <unk> às vezes: o modelo aprende a APONTAR, não decorar
P_AVISO_SIMULADO = 0.40      # parte dos exemplos em que a pessoa já tinha avisado uma atividade (aprende a respeitar)
P_PERGUNTA = 0.5             # parte das perguntas escritas com "?"
# Quem relata depois de um aviso quase sempre está MUDANDO de atividade. Sem isso o modelo aprende o atalho
# "r_compromisso -> a_compromisso" e ignora o que a pessoa acabou de dizer ("estou na academia").
P_RELATO_MUDA = 0.85
# Palavras novas ao vivo viram <unk>. Para o modelo aprender o que fazer com elas, parte das frases do TREINO
# tem palavras trocadas por <unk>: muitas nas perguntas fora do assunto ("o que e <unk> <unk>" -> recusa) e
# poucas nas demais (uma palavra nova numa pergunta da rotina não pode virar recusa).
P_UNK_FORA, P_UNK_PALAVRA_FORA = 0.6, 0.6     # 60 % das frases fora do assunto; cada palavra de assunto com 60 %
P_UNK_COMUM = 0.08                            # 8 % das demais frases (menos relatos) perdem UMA palavra de assunto
PERGUNTAS = ("umidade", "temperatura", "luz", "ambiente", "conselho", "rotina", "agenda", "outro_momento", "ajuda",
             "desconhecida", "semana", "perguntar_fato")
COM_AR_CONDICIONADO = ("faculdade", "trabalho")   # nesses lugares a dica é o ar-condicionado, não o ventilador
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
    origem: str                       # "real" | "cobertura" | "relato" | "conversa"
    ficha: Tuple[str, ...] = ()       # o que o modelo deve extrair da frase (dia, período, hora, ponteiros <cN>)

    def sequencia(self) -> Tuple[List[str], int]:
        return sq.sequencia_completa(self.contexto, self.usuario, self.intencao, self.atividade, self.resposta,
                                     self.ficha)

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


def _validar_memoria(m) -> None:
    if not isinstance(m, dict):
        raise ValueError("gramática: falta a seção 'memoria'")
    for chave in ("oque", "oque_teste", "materias", "materias_teste", "professores", "professores_teste",
                  "plano_verbos", "plano_padroes", "ensinar_prof", "ensinar_aula", "semana_geral", "semana_dia", "semana_hora",
                  "perguntar_materia", "perguntar_geral", "resposta_plano", "resposta_ensinar", "resposta_consulta"):
        _lista_de_textos(m.get(chave), f"memoria.{chave}")
    for treino, teste in (("oque", "oque_teste"), ("materias", "materias_teste"), ("professores", "professores_teste")):
        if set(m[treino]) & set(m[teste]):
            raise ValueError(f"gramática: 'memoria.{teste}' não pode repetir itens de 'memoria.{treino}'")
    for chave in ("semana_hoje", "semana_periodo"):         # opcionais (v1.1)
        if chave in m:
            _lista_de_textos(m[chave], f"memoria.{chave}")
    for frase in m.get("semana_periodo", ()):
        if "{dia}" not in frase or "{periodo}" not in frase:
            raise ValueError(f"gramática: 'memoria.semana_periodo' precisa de {{dia}} e {{periodo}} em {frase!r}")
    exigidos = {"plano_padroes": ("{quando}", "{verbo}", "{oque}"), "ensinar_prof": ("{materia}", "{prof}"),
                "ensinar_aula": ("{materia}", "{quando}"), "semana_dia": ("{dia}",), "semana_hora": ("{dia}", "{hora}"), "perguntar_materia": ("{materia}",),
                "resposta_plano": (c.MARCADOR_EVENTO,), "resposta_ensinar": (c.MARCADOR_FATO,),
                "resposta_consulta": (c.MARCADOR_INFO,)}
    for chave, campos in exigidos.items():
        for frase in m[chave]:
            if not all(x in frase for x in campos):
                raise ValueError(f"gramática: 'memoria.{chave}' precisa de {campos} em {frase!r}")
    if set(m.get("dias", {})) != set(c.DIAS) or set(m.get("periodos", {})) != set(c.PERIODOS_FICHA):
        raise ValueError("gramática: 'memoria.dias' e 'memoria.periodos' precisam de todos os dias e períodos")


def validar_gramatica(g, atividades: Sequence[str]) -> None:
    """Confere o arquivo da gramática; ValueError em português diz exatamente o que falta."""
    if not isinstance(g, dict) or not isinstance(g.get("usuario"), dict) or not isinstance(g.get("resposta"), dict):
        raise ValueError("gramática: faltam as seções 'usuario' e 'resposta'")
    u, r = g["usuario"], g["resposta"]
    for intencao in c.INTENCOES:
        if intencao != "relato" and intencao not in MEMORIA:
            _lista_de_textos(u.get(intencao), f"usuario.{intencao}")
    _validar_memoria(g.get("memoria"))
    _lista_de_textos(u.get("desconhecida_teste"), "usuario.desconhecida_teste")
    repetidas = set(u["desconhecida"]) & set(u["desconhecida_teste"])
    if repetidas:
        raise ValueError(f"gramática: 'desconhecida_teste' não pode repetir frases do treino: {sorted(repetidas)}")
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
    for chave in ("abertura_relato", "rotina_frase", "aviso_frase", "resumo", "conselho_frase", "tudo_certo",
                  "sem_leitura", "leitura_velha", "desconhecida", "temp_numero", "umid_numero", "agenda_frase",
                  "agenda_sem_proxima", "agenda_outro_dia", "outro_momento", "agora_leitura", "comentario",
                  "comentario_aprendo", "ajuda", "ajuda_exemplos"):
        _lista_de_textos(r.get(chave), f"resposta.{chave}")
    for chave, esperado in (("abertura_relato", "{esta}"), ("rotina_frase", "{esta}"), ("aviso_frase", "{esta}"),
                            ("resumo", "{partes}"), ("conselho_frase", "{acoes}"), ("agenda_frase", c.MARCADOR_PROX)):
        for frase in r[chave]:
            if esperado not in frase:
                raise ValueError(f"gramática: 'resposta.{chave}' tem frase sem {esperado}: {frase!r}")
    for frase in r["temp_numero"]:
        if c.MARCADOR_TEMP not in frase:
            raise ValueError(f"gramática: 'temp_numero' sem {c.MARCADOR_TEMP}: {frase!r}")
    for frase in r["umid_numero"]:
        if c.MARCADOR_UMID not in frase:
            raise ValueError(f"gramática: 'umid_numero' sem {c.MARCADOR_UMID}: {frase!r}")
    for chave in ("saudacao_hora", "fecho_periodo"):
        for parte in c.PERIODOS:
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
    for k in ("agua", "ventilar", "ar", "janela", "acender", "cortina"):
        _lista_de_textos((r.get("acao") or {}).get(k), f"resposta.acao.{k}")
    for k in ("temp", "umid", "luz"):
        _lista_de_textos((r.get("sem_variavel") or {}).get(k), f"resposta.sem_variavel.{k}")
    if not isinstance(r.get("esta"), dict) or not isinstance(r.get("grupo"), dict) or not isinstance(r.get("fecho"), dict):
        raise ValueError("gramática: faltam 'resposta.esta', 'resposta.grupo' ou 'resposta.fecho'")
    for slug in atividades:
        if not isinstance(r["esta"].get(slug), str):
            raise ValueError(f"gramática: falta 'resposta.esta.{slug}'")
        grupo = r["grupo"].get(slug)
        if grupo != "periodo" and grupo not in r["fecho"]:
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


def _fecho(rng: random.Random, g: dict, slug: str, hora: int) -> str:
    """Despedida da atividade; as atividades do grupo 'periodo' (e as sem grupo) usam a hora do dia."""
    grupo = g["resposta"]["grupo"].get(slug, "periodo")
    if grupo == "periodo" or grupo not in g["resposta"]["fecho"]:
        return _pick(rng, g["resposta"]["fecho_periodo"][c.periodo_de_hora(hora)])
    return _pick(rng, g["resposta"]["fecho"][grupo])


def _frase_acoes(rng: random.Random, g: dict, ids: Sequence[str], atividade: str = "") -> str:
    """'Vale beber água e ventilar o ambiente.' ou 'Está tudo certo por aqui.' Na faculdade: ar-condicionado."""
    r = g["resposta"]
    if atividade in COM_AR_CONDICIONADO:
        ids = ["ar" if i == "ventilar" else i for i in ids if i != "janela"]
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


def _bloco_variavel(rng: random.Random, g: dict, ctx: c.Contexto, tipo: str, atividade: str = "") -> List[str]:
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
    frases.append(_frase_acoes(rng, g, ids, atividade))
    if ctx.sensor == "s_velha":
        frases.append(_pick(rng, r["leitura_velha"]))
    return frases


def _saudacao_hora(rng: random.Random, g: dict, hora: int) -> str:
    return _pick(rng, g["resposta"]["saudacao_hora"][c.periodo_de_hora(hora)])


def _onde_esta(rng: random.Random, g: dict, ctx: c.Contexto, atividade: str) -> str:
    """Se a pessoa avisou, respeita o aviso; senão, fala da rotina."""
    chave = "aviso_frase" if ctx.aviso else "rotina_frase"
    return _pick(rng, g["resposta"][chave]).format(esta=_esta(g, atividade))


def compor_resposta(rng: random.Random, g: dict, intencao: str, ctx: c.Contexto, atividade: str) -> str:
    """Texto da resposta (com marcadores) para a intenção, o contexto e a atividade."""
    r = g["resposta"]
    esta = _esta(g, atividade)
    if intencao in MEMORIA:
        m = g["memoria"]
        chave = {"plano": "resposta_plano", "ensinar": "resposta_ensinar"}.get(intencao, "resposta_consulta")
        return _pick(rng, m[chave])
    if intencao == "relato":
        frases = [_pick(rng, r["abertura_relato"]).format(esta=esta)] + _bloco_ambiente(rng, g, ctx)
        if not _sem_dados(ctx):
            frases.append(_frase_acoes(rng, g, _ids_gerais(ctx), atividade))
        frases.append(_fecho(rng, g, atividade, ctx.hora))
    elif intencao == "saudacao":
        frases = [_saudacao_hora(rng, g, ctx.hora), _onde_esta(rng, g, ctx, atividade)]
        frases += _bloco_ambiente(rng, g, ctx)
    elif intencao == "umidade":
        frases = _bloco_variavel(rng, g, ctx, "umid", atividade)
    elif intencao == "temperatura":
        frases = _bloco_variavel(rng, g, ctx, "temp", atividade)
    elif intencao == "luz":
        frases = _bloco_variavel(rng, g, ctx, "luz", atividade)
    elif intencao == "ambiente":
        frases = _bloco_ambiente(rng, g, ctx)
        if not _sem_dados(ctx):
            frases.append(_frase_acoes(rng, g, _ids_gerais(ctx), atividade))
    elif intencao == "conselho":
        if _sem_dados(ctx):
            frases = [_pick(rng, r["sem_leitura"]), _onde_esta(rng, g, ctx, atividade)]
        else:
            frases = [_frase_acoes(rng, g, _ids_gerais(ctx), atividade), _fecho(rng, g, atividade, ctx.hora)]
    elif intencao == "rotina":
        frases = [_onde_esta(rng, g, ctx, atividade)]
        if ctx.prox and rng.random() < 0.5:
            frases.append(_pick(rng, r["agenda_frase"]))
        frases.append(_fecho(rng, g, atividade, ctx.hora))
    elif intencao == "agenda":
        frases = [_pick(rng, r["agenda_frase"]) if ctx.prox else _pick(rng, r["agenda_sem_proxima"])]
        if rng.random() < 0.35:
            frases.append(_pick(rng, r["agenda_outro_dia"]))
    elif intencao == "outro_momento":
        frases = [_pick(rng, r["outro_momento"])]
        if _sem_dados(ctx):
            frases.append(_pick(rng, r["sem_leitura"]))
        elif rng.random() < 0.6:
            frases.append(_pick(rng, r["agora_leitura"]))
            frases += _bloco_ambiente(rng, g, ctx)
    elif intencao == "comentario":
        frases = [_pick(rng, r["comentario"])]
        if rng.random() < 0.4:
            frases.append(_pick(rng, r["comentario_aprendo"]))
    elif intencao == "ajuda":
        frases = [_pick(rng, r["ajuda"]), _pick(rng, r["ajuda_exemplos"])]
    elif intencao == "desconhecida":
        frases = [_pick(rng, r["desconhecida"])]
    else:
        raise ValueError(f"intenção desconhecida: {intencao!r}")
    return " ".join(frases)


def mascarar_desconhecidas(rng: random.Random, fala: Sequence[str], intencao: str) -> List[str]:
    """Troca algumas palavras de assunto por <unk> (só no treino). Palavras vazias e o '?' ficam."""
    fala = list(fala)
    idx = [i for i, p in enumerate(fala) if p not in tx.PALAVRAS_VAZIAS]
    if not idx:
        return fala
    if intencao == "desconhecida":
        if rng.random() < P_UNK_FORA:
            trocar = [i for i in idx if rng.random() < P_UNK_PALAVRA_FORA] or [rng.choice(idx)]
            for i in trocar:
                fala[i] = tx.DESCONHECIDA
    elif intencao != "relato" and rng.random() < P_UNK_COMUM and len(idx) >= 2:   # no relato, a palavra É a atividade
        fala[rng.choice(idx)] = tx.DESCONHECIDA
    return fala


def compor_fala(rng: random.Random, g: dict, intencao: str, atividade: str, parte: str = "treino") -> str:
    """O que a pessoa digitaria para essa intenção (já com um pouco de variação).

    No TESTE, as perguntas fora do assunto vêm de 'desconhecida_teste', que o treino nunca vê."""
    u = g["usuario"]
    if intencao == "relato":
        texto = _pick(rng, u["relato_padroes"]).format(x=_pick(rng, u["relato_atividades"][atividade]))
    else:
        lista = u["desconhecida_teste"] if intencao == "desconhecida" and parte == "teste" else u[intencao]
        texto = _pick(rng, lista)
        if intencao not in ("saudacao", "comentario") and rng.random() < 0.12:
            texto = _pick(rng, ("oi ", "aura ", "ola ", "me fala ")) + texto
        if intencao in ("umidade", "temperatura", "luz", "ambiente", "rotina") and rng.random() < 0.08 \
                and "agora" not in texto.split():
            texto += " agora"
        if intencao in PERGUNTAS and rng.random() < P_PERGUNTA:
            texto += "?"
    return texto


def _quando(rng: random.Random, m: dict, recorrente: bool) -> Tuple[str, List[str]]:
    """Texto de QUANDO e a parte da ficha correspondente, na ordem canônica: dia, rep, período, hora."""
    dia_txt = lambda d: _pick(rng, m["dias"][d])                                           # noqa: E731
    todo = lambda d: "todo" if d in ("sab", "dom") else "toda"                              # noqa: E731
    no = lambda d: "no" if d in ("sab", "dom") else "na"                                    # noqa: E731
    per = rng.choice(c.PERIODOS_FICHA)
    hora = rng.choice((7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21))
    hora_txt = _pick(rng, (f"as {hora}h", f"as {hora} horas", f"as {hora}"))
    if recorrente:
        d = rng.choice(c.DIAS)
        forma = rng.random()
        if forma < 0.35:
            return f"{todo(d)} {dia_txt(d)}", [f"f_dia_{d}", "f_rep"]
        if forma < 0.7:
            return f"{_pick(rng, (todo(d), no(d)))} {dia_txt(d)} {_pick(rng, m['periodos'][per])}", \
                [f"f_dia_{d}", "f_rep", f"f_per_{per}"]
        return f"{_pick(rng, (todo(d), no(d)))} {dia_txt(d)} {hora_txt}", [f"f_dia_{d}", "f_rep", f"f_h_{hora}"]
    forma = rng.random()
    if forma < 0.2:
        return _pick(rng, ("mais tarde", "daqui a pouco", "hoje", "depois")), ["f_dia_hoje"]
    if forma < 0.4:
        return f"hoje {_pick(rng, m['periodos'][per])}", ["f_dia_hoje", f"f_per_{per}"]
    if forma < 0.55:
        base = "amanha"
        return (base, ["f_dia_amanha"]) if rng.random() < 0.4 else \
            (f"{base} {_pick(rng, m['periodos'][per])}", ["f_dia_amanha", f"f_per_{per}"])
    if forma < 0.8:
        d = rng.choice(c.DIAS)
        txt = f"{_pick(rng, ('', no(d) + ' '))}{dia_txt(d)}"
        return (txt, [f"f_dia_{d}"]) if rng.random() < 0.4 else \
            (f"{txt} {_pick(rng, m['periodos'][per])}", [f"f_dia_{d}", f"f_per_{per}"])
    dia = _pick(rng, (("hoje", "f_dia_hoje"), ("amanha", "f_dia_amanha"), ("", "f_dia_hoje")))
    return f"{dia[0]} {hora_txt}".strip(), [dia[1], f"f_h_{hora}"]


def _posicoes(tokens: Sequence[str], pedaco: Sequence[str]) -> Optional[List[int]]:
    """Posições da ÚLTIMA ocorrência de `pedaco` dentro de `tokens` (None se não estiver)."""
    n = len(pedaco)
    for i in range(len(tokens) - n, -1, -1):
        if list(tokens[i:i + n]) == list(pedaco):
            return list(range(i, i + n))
    return None


def compor_memoria(rng: random.Random, g: dict, intencao: str, parte: str = "treino") -> Tuple[List[str], List[str]]:
    """(palavras da pessoa, ficha) para plano/ensinar/semana/perguntar_fato. Nos ponteiros, <cN> = N-ésima palavra."""
    m = g["memoria"]
    sufixo = "_teste" if parte == "teste" else ""
    for _ in range(12):
        slots: List[Tuple[str, str]] = []          # (campo da ficha, valor)
        tempo: List[str] = []
        if intencao == "plano":
            quando, tempo = _quando(rng, m, recorrente=False)
            oque = _pick(rng, m["oque" + sufixo])
            texto = _pick(rng, m["plano_padroes"]).format(quando=quando, verbo=_pick(rng, m["plano_verbos"]), oque=oque)
            slots = [("f_oque", oque)]
        elif intencao == "ensinar":
            materia = _pick(rng, m["materias" + sufixo])
            if rng.random() < 0.55:
                prof = _pick(rng, m["professores" + sufixo])
                texto = _pick(rng, m["ensinar_prof"]).format(materia=materia, prof=prof)
                slots = [("f_materia", materia), ("f_prof", prof)]
            else:
                quando, tempo = _quando(rng, m, recorrente=True)
                texto = _pick(rng, m["ensinar_aula"]).format(materia=materia, quando=quando)
                slots = [("f_materia", materia)]
        elif intencao == "semana":
            forma = rng.random()
            if forma < 0.25:
                texto = _pick(rng, m["semana_geral"])
            elif forma < 0.40 and m.get("semana_hoje"):      # "quais meus planos": sem dia = hoje
                texto = _pick(rng, m["semana_hoje"])
                tempo = ["f_dia_hoje"]
            elif forma < 0.55 and m.get("semana_periodo"):   # "o que tenho hoje a noite": o dia, só no período
                d = rng.choice(("hoje", "hoje", "hoje", "amanha") + c.DIAS)
                artigo = "no " if d in ("sab", "dom") else "na "
                dia_txt = d if d in ("hoje", "amanha") else _pick(rng, ("", artigo)) + _pick(rng, m["dias"][d])
                if d == "hoje" and rng.random() < 0.3:
                    dia_txt = ""                              # "o que tenho a noite" também é hoje
                per = rng.choice(c.PERIODOS_FICHA)
                texto = _pick(rng, m["semana_periodo"]).format(dia=dia_txt.strip(), periodo=_pick(rng, m["periodos"][per]))
                tempo = [f"f_dia_{d}", f"f_per_{per}"]
            elif forma < 0.70:                       # "o que tenho hoje as 19": o que há NAQUELA hora
                d = rng.choice(("hoje", "hoje", "amanha") + c.DIAS)
                artigo = "no " if d in ("sab", "dom") else "na "
                dia_txt = d if d in ("hoje", "amanha") else _pick(rng, ("", artigo)) + _pick(rng, m["dias"][d])
                hora = rng.choice((7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22))
                hora_txt = _pick(rng, (f"as {hora}h", f"as {hora} horas", f"as {hora}", f"para as {hora}",
                                       f"pras {hora}", f"{hora}h"))
                texto = _pick(rng, m["semana_hora"]).format(dia=dia_txt.strip(), hora=hora_txt)
                tempo = [f"f_dia_{d}", f"f_h_{hora}"]
            else:
                d = rng.choice(("hoje", "amanha") + c.DIAS)
                artigo = "no " if d in ("sab", "dom") else "na "
                dia_txt = d if d in ("hoje", "amanha") else _pick(rng, ("", artigo)) + _pick(rng, m["dias"][d])
                texto = _pick(rng, m["semana_dia"]).format(dia=dia_txt.strip())
                tempo = [f"f_dia_{d}"]
        elif intencao == "perguntar_fato":
            if rng.random() < 0.6:
                materia = _pick(rng, m["materias" + sufixo])
                texto = _pick(rng, m["perguntar_materia"]).format(materia=materia)
                slots = [("f_materia", materia)]
            else:
                texto = _pick(rng, m["perguntar_geral"])
        else:
            raise ValueError(f"intenção sem memória: {intencao}")
        texto = " ".join(texto.replace("pra na ", "pra ").replace("pra no ", "pro ").replace("de na ", "de ")
                         .replace("de no ", "do ").split())
        if rng.random() < 0.1:
            texto = _pick(rng, ("oi ", "aura ", "ola ")) + texto
        if intencao in PERGUNTAS and rng.random() < P_PERGUNTA:
            texto += "?"
        fala = tx.tokens_usuario(texto)
        ficha = list(tempo)
        ok = True
        for campo, valor in slots:
            pos = _posicoes(fala, tx.tokens_usuario(valor))
            if pos is None:
                ok = False
                break
            ficha += [campo] + [c.COPIAS[i] for i in pos]
        if ok and len(ficha) <= c.MAX_FICHA:
            if parte == "treino" and slots and rng.random() < P_UNK_NOME:
                for campo, valor in slots:
                    for i in _posicoes(fala, tx.tokens_usuario(valor)) or ():
                        if fala[i] not in tx.PALAVRAS_VAZIAS:
                            fala[i] = tx.DESCONHECIDA
            return fala, ficha
    raise ValueError(f"não consegui montar uma frase de {intencao} que caiba em {tx.MAX_TOKENS_USUARIO} palavras")


# ======================================================================================
# Exemplos e corpus
# ======================================================================================
def _atividade_do_momento(rotina: ro.Rotina, relatos: Sequence[Tuple[int, str]], dt_local: datetime,
                          ts: Optional[int]) -> Tuple[str, Optional[str]]:
    """(atividade, aviso): o aviso é a atividade avisada e ainda válida, ou None."""
    avisos = [(t, a) for t, a in relatos if ts is not None and t <= ts]
    atividade, origem = ro.atividade_efetiva(rotina, avisos, dt_local)
    return atividade, (atividade if origem == ro.ORIGEM_AVISO else None)


def _contexto_exemplo(rng: random.Random, rotina: ro.Rotina, cfg: dict, dt_local: datetime, idade, lei,
                      atividade: str, aviso: Optional[str], possiveis: Sequence[str]) -> Tuple[c.Contexto, str]:
    """Contexto completo (com período, aviso e próxima atividade). Em parte dos exemplos simula um aviso da pessoa."""
    if aviso is None and possiveis and rng.random() < P_AVISO_SIMULADO:
        aviso = _pick(rng, [a for a in possiveis if a != "livre"] or list(possiveis))
        atividade = aviso
    prox = ro.proxima_atividade(rotina, dt_local)
    nome, minutos = (_esta_nome(prox[0]), prox[1]) if prox else (None, None)
    ctx = c.construir(dt_local.weekday(), dt_local.hour, idade, getattr(lei, "temp_c", None),
                      getattr(lei, "umid_pct", None), getattr(lei, "ldr", None), cfg, aviso, nome, minutos)
    return ctx, atividade


def _esta_nome(slug: str) -> str:
    return slug.replace("_", " ")


def _escolher_intencao(rng: random.Random) -> str:
    x, acumulado = rng.random(), 0.0
    for nome, peso in PESOS_INTENCAO.items():
        acumulado += peso
        if x < acumulado:
            return nome
    return "desconhecida"


def _idade_simulada(rng: random.Random) -> Optional[int]:
    x = rng.random()
    if x < P_SEM_LEITURA:
        return None
    if x < P_SEM_LEITURA + P_LEITURA_VELHA:
        return rng.randint(c.LEITURA_VELHA_S + 20, c.LEITURA_MUITO_VELHA_S - 100)
    return rng.randint(0, 60)


def gerar_exemplo(rng: random.Random, g: dict, ctx: c.Contexto, atividade_agora: str, relatos_possiveis: Sequence[str],
                  origem: str, ts: Optional[int], intencao: Optional[str] = None,
                  atividade_relato: Optional[str] = None, parte: str = "treino") -> Exemplo:
    """Um exemplo completo. Sem `intencao`, sorteia uma. Em 'relato', a atividade é a que a pessoa disse."""
    intencao = intencao or _escolher_intencao(rng)
    atividade = atividade_agora
    if intencao == "relato":
        outras = [a for a in relatos_possiveis if a != ctx.aviso]
        if atividade_relato:
            atividade = atividade_relato
        elif ctx.aviso and outras and rng.random() < P_RELATO_MUDA:
            atividade = _pick(rng, outras)
        else:
            atividade = _pick(rng, relatos_possiveis)
    for _ in range(8):                       # frases longas demais são sorteadas de novo
        ficha: List[str] = []
        if intencao in MEMORIA:
            fala, ficha = compor_memoria(rng, g, intencao, parte)
        else:
            fala = tx.tokens_usuario(compor_fala(rng, g, intencao, atividade, parte))
            if parte == "treino":
                fala = mascarar_desconhecidas(rng, fala, intencao)
        resposta = tx.tokens_resposta(compor_resposta(rng, g, intencao, ctx, atividade))
        if len(resposta) <= sq.MAX_RESPOSTA:
            return Exemplo(ts, ctx.tokens, tuple(fala), intencao, atividade, tuple(resposta), origem, tuple(ficha))
    raise ValueError(f"não consegui gerar resposta curta para a intenção {intencao!r}; encurte as frases da gramática")


def _dt_cobertura(dia: int, hora: int, minuto: int) -> datetime:
    base = datetime.combine(SEGUNDA_DE_REFERENCIA + timedelta(days=dia), datetime.min.time())
    return base.replace(hour=hora, minute=minuto)


def construir_corpus(leituras, cfg: dict, rotina: ro.Rotina, g: dict, relatos: Sequence[Tuple[int, str]] = (),
                     conversas: Sequence[dict] = (),
                     semente: int = 42, n_treino: int = 6000, n_validacao: int = 600, n_teste: int = 600,
                     n_cobertura: int = 3000, fracoes: Tuple[float, float] = (0.70, 0.15),
                     minimo_por_parte: int = 30) -> Dict[str, List[Exemplo]]:
    """Corpus dividido em 'treino', 'validacao' e 'teste' por ORDEM DE TEMPO das leituras."""
    if not (0 < fracoes[0] < fracoes[0] + fracoes[1] < 1):
        raise ValueError(f"frações inválidas: {fracoes}")
    leituras = sorted(leituras, key=lambda x: x.ts)
    if len(leituras) < 3 * minimo_por_parte:
        raise ValueError(f"poucas leituras ({len(leituras)}): preciso de pelo menos {3 * minimo_por_parte} "
                         "para dividir em treino, validação e teste")
    t0, t1 = leituras[0].ts, leituras[-1].ts
    corte_treino = t0 + fracoes[0] * (t1 - t0)
    corte_val = t0 + (fracoes[0] + fracoes[1]) * (t1 - t0)

    def parte_de(ts: float) -> str:
        return "treino" if ts <= corte_treino else "validacao" if ts <= corte_val else "teste"

    linhas: Dict[str, list] = {p: [] for p in PARTES}
    for lei in leituras:
        linhas[parte_de(lei.ts)].append(lei)
    for p in PARTES:
        if len(linhas[p]) < minimo_por_parte:
            raise ValueError(f"a parte '{p}' ficou com {len(linhas[p])} leituras (mínimo {minimo_por_parte}): "
                             "as leituras estão muito concentradas no tempo ou há um buraco grande")

    atividades = atividades_do_modelo(rotina)
    possiveis = [a for a in g["usuario"]["relato_atividades"] if a in atividades]
    relatos = sorted((int(t), a) for t, a in relatos if a in atividades)
    tamanhos = {"treino": n_treino, "validacao": n_validacao, "teste": n_teste}
    corpus: Dict[str, List[Exemplo]] = {p: [] for p in PARTES}

    for parte in PARTES:
        rng = random.Random(f"{semente}:{parte}")
        for _ in range(tamanhos[parte]):
            lei = linhas[parte][rng.randrange(len(linhas[parte]))]
            dt = datetime.fromtimestamp(lei.ts, tz=ro.FUSO_LOCAL)
            atividade, aviso = _atividade_do_momento(rotina, relatos, dt, lei.ts)
            ctx, atividade = _contexto_exemplo(rng, rotina, cfg, dt, _idade_simulada(rng), lei, atividade, aviso,
                                               possiveis)
            corpus[parte].append(gerar_exemplo(rng, g, ctx, atividade, possiveis, "real", lei.ts, parte=parte))

    # Cobertura: horários sorteados na semana toda, SÓ no treino (o modelo precisa ver todos os dias e horas).
    rng = random.Random(f"{semente}:cobertura")
    for _ in range(n_cobertura):
        lei = linhas["treino"][rng.randrange(len(linhas["treino"]))]
        dia, hora, minuto = rng.randrange(7), rng.randrange(24), rng.randrange(60)
        dt = _dt_cobertura(dia, hora, minuto).replace(tzinfo=ro.FUSO_LOCAL)
        atividade = ro.atividade_efetiva(rotina, (), dt)[0]
        ctx, atividade = _contexto_exemplo(rng, rotina, cfg, dt, _idade_simulada(rng), lei, atividade, None, possiveis)
        corpus["treino"].append(gerar_exemplo(rng, g, ctx, atividade, possiveis, "cobertura", None))

    # Relatos reais: a pessoa disse o que estava fazendo naquele instante. Vão para a parte do tempo deles.
    tempos = [x.ts for x in leituras]
    rng = random.Random(f"{semente}:relatos")
    for ts, slug in relatos:
        if slug not in possiveis:
            continue
        i = bisect.bisect_left(tempos, ts)
        candidatos = [leituras[j] for j in (i - 1, i) if 0 <= j < len(leituras)]
        lei = min(candidatos, key=lambda x: abs(x.ts - ts)) if candidatos else None
        idade = abs(lei.ts - ts) if lei is not None and abs(lei.ts - ts) <= JANELA_RELATO_S else None
        dt = datetime.fromtimestamp(ts, tz=ro.FUSO_LOCAL)
        anterior, aviso_antes = _atividade_do_momento(rotina, [x for x in relatos if x[0] < ts], dt, ts - 1)
        ctx, _ = _contexto_exemplo(random.Random(0), rotina, cfg, dt, idade if lei is not None else None, lei,
                                   anterior, aviso_antes or "nenhum", [])
        ctx = c.construir(dt.weekday(), dt.hour, idade if lei is not None else None, getattr(lei, "temp_c", None),
                          getattr(lei, "umid_pct", None), getattr(lei, "ldr", None), cfg, aviso_antes,
                          ctx.prox, ctx.prox_min)
        parte = parte_de(ts) if ts >= t0 else "treino"
        for _ in range(3):
            corpus[parte].append(gerar_exemplo(rng, g, ctx, slug, possiveis, "relato", ts, "relato", slug, parte))
    # Conversas CONFIRMADAS pela pessoa (memória): a frase real dela, com a ficha confirmada, entra no TREINO.
    rng = random.Random(f"{semente}:conversas")
    for conv in conversas:
        ex = exemplo_de_conversa(rng, g, conv, cfg, rotina)
        if ex is not None:
            corpus["treino"].extend([ex] * 3)
    return corpus


INTENCAO_DO_TIPO = {"eventos": "plano", "professores": "ensinar", "aulas": "ensinar"}


def conversa_valida(conv) -> bool:
    """Frase + tipo + ficha coerentes (ponteiros só para palavras que existem). Usado no PROCESSED e no corpus."""
    if not isinstance(conv, dict) or conv.get("tipo") not in INTENCAO_DO_TIPO or not isinstance(conv.get("fala"), str):
        return False
    fala, ficha = tx.tokens_usuario(conv["fala"]), conv.get("ficha")
    if not fala or not isinstance(ficha, list) or not ficha or len(ficha) > c.MAX_FICHA:
        return False
    if not all(t in c.FICHA_TOKENS and (t not in c.COPIAS or c.COPIAS.index(t) < len(fala)) for t in ficha):
        return False
    # Cada campo copiado (o que, matéria, professor) precisa ser nome de alguma coisa. Confirmações erradas como
    # "Fale a rotina de hoje" -> o que = "hoje" NÃO podem virar treino (o modelo aprenderia o erro, com peso 3).
    originais, campos, campo = tx.palavras_originais(conv["fala"]), {}, None
    for t in ficha:
        if t in c.CAMPOS_FICHA:
            campo = t
            campos.setdefault(campo, [])
        elif t in c.COPIAS and campo is not None:
            i = c.COPIAS.index(t)
            if i < len(originais):
                campos[campo].append(originais[i])
        else:
            campo = None
    if conv["tipo"] == "eventos" and "f_oque" not in campos:
        return False
    return all(tx.nome_util(palavras) for palavras in campos.values())


def exemplo_de_conversa(rng: random.Random, g: dict, conv: dict, cfg: dict, rotina: ro.Rotina) -> Optional[Exemplo]:
    if not conversa_valida(conv):
        return None
    ts = conv.get("ts") if isinstance(conv.get("ts"), int) else None
    dt = datetime.fromtimestamp(ts, tz=ro.FUSO_LOCAL) if ts else datetime(2026, 11, 23, 12, tzinfo=ro.FUSO_LOCAL)
    atividade, _ = ro.atividade_efetiva(rotina, [], dt)
    ctx = c.construir(dt.weekday(), dt.hour, None, None, None, None, cfg)
    intencao = INTENCAO_DO_TIPO[conv["tipo"]]
    resposta = tx.tokens_resposta(compor_resposta(rng, g, intencao, ctx, atividade))
    return Exemplo(ts, ctx.tokens, tuple(tx.tokens_usuario(conv["fala"])), intencao, atividade, tuple(resposta),
                   "conversa", tuple(conv["ficha"]))


def salvar_jsonl(exemplos: Iterable[Exemplo], caminho) -> None:
    """Camada CURATED: um exemplo por linha, em JSON (legível e versionável pelo DVC)."""
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        for e in exemplos:
            f.write(json.dumps({"ts": e.ts, "contexto": list(e.contexto), "usuario": list(e.usuario),
                                "intencao": e.intencao, "atividade": e.atividade, "resposta": list(e.resposta),
                                "origem": e.origem, "ficha": list(e.ficha)}, ensure_ascii=False) + "\n")


def ler_jsonl(caminho) -> List[Exemplo]:
    exemplos = []
    with open(caminho, encoding="utf-8") as f:
        for n, linha in enumerate(f, 1):
            if not linha.strip():
                continue
            try:
                d = json.loads(linha)
                exemplos.append(Exemplo(d["ts"], tuple(d["contexto"]), tuple(d["usuario"]), d["intencao"],
                                        d["atividade"], tuple(d["resposta"]), d["origem"], tuple(d.get("ficha", ()))))
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f"{caminho}: linha {n} inválida ({e})") from None
    return exemplos


def palavras_do_corpus(exemplos: Iterable[Exemplo]) -> Tuple[set, set]:
    """(palavras da pessoa, palavras da resposta) de um conjunto de exemplos (usado só com o TREINO)."""
    usuario, resposta = set(), set()
    for e in exemplos:
        usuario.update(e.usuario)
        resposta.update(e.resposta)
    return usuario, resposta


# ======================================================================================
# Arquivos e linha de comando
# ======================================================================================
def ler_relatos_csv(caminho, atividades: Sequence[str]) -> List[Tuple[int, str]]:
    """CSV com colunas ts_utc,atividade (os avisos do Firebase). Linhas inválidas são ignoradas."""
    caminho = Path(caminho)
    if not caminho.exists():
        return []
    saida: List[Tuple[int, str]] = []
    with caminho.open(newline="", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            try:
                ts, atividade = int(float(linha["ts_utc"])), str(linha["atividade"]).strip()
            except (KeyError, ValueError, TypeError):
                continue
            if atividade in atividades:
                saida.append((ts, atividade))
    return saida


def estatisticas(corpus: Dict[str, List[Exemplo]]) -> Dict[str, dict]:
    saida = {}
    for parte, exemplos in corpus.items():
        por_intencao: Dict[str, int] = {}
        por_origem: Dict[str, int] = {}
        for e in exemplos:
            por_intencao[e.intencao] = por_intencao.get(e.intencao, 0) + 1
            por_origem[e.origem] = por_origem.get(e.origem, 0) + 1
        saida[parte] = {"exemplos": len(exemplos), "por_intencao": por_intencao, "por_origem": por_origem}
    return saida


def main(argv: Optional[Sequence[str]] = None) -> int:
    from coleta.baixar_firebase import ler_csv
    ap = argparse.ArgumentParser(description="Mostra (e opcionalmente salva) o texto de treino gerado.")
    ap.add_argument("--csv", default="data/raw/leituras.csv")
    ap.add_argument("--relatos", default="data/raw/atividades.csv")
    ap.add_argument("--amostras", type=int, default=12, help="quantos exemplos mostrar do treino")
    ap.add_argument("--saida", default="", help="salva todos os exemplos em um arquivo .jsonl (para ler ou entregar)")
    ap.add_argument("--semente", type=int, default=42)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    rotina = ro.ler_rotina("rotina.yaml")
    g = carregar_gramatica(atividades_do_modelo(rotina))
    relatos = ler_relatos_csv(args.relatos, atividades_do_modelo(rotina))
    try:
        corpus = construir_corpus(ler_csv(args.csv), cfg, rotina, g, relatos, semente=args.semente)
    except (ValueError, OSError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    print(json.dumps(estatisticas(corpus), ensure_ascii=False, indent=1))
    for e in corpus["treino"][:args.amostras]:
        t = e.como_texto()
        print(f"\n[{t['origem']}] {t['contexto']}\n  pessoa: {t['usuario']}\n  atividade: {t['atividade']} | intenção: {t['intencao']}"
              f"\n  resposta: {t['resposta']}")
    if args.saida:
        Path(args.saida).parent.mkdir(parents=True, exist_ok=True)
        with open(args.saida, "w", encoding="utf-8") as f:
            for parte, exemplos in corpus.items():
                for e in exemplos:
                    f.write(json.dumps({"parte": parte, **e.como_texto()}, ensure_ascii=False) + "\n")
        print(f"\nSalvo em {args.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
