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
PESOS_INTENCAO = {"relato": 0.20, "saudacao": 0.07, "umidade": 0.09, "temperatura": 0.09, "luz": 0.06,
                  "ambiente": 0.09, "conselho": 0.06, "rotina": 0.07, "agenda": 0.07, "outro_momento": 0.06,
                  "comentario": 0.04, "ajuda": 0.03, "desconhecida": 0.07}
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
             "desconhecida")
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
        fala = tx.tokens_usuario(compor_fala(rng, g, intencao, atividade, parte))
        if parte == "treino":
            fala = mascarar_desconhecidas(rng, fala, intencao)
        resposta = tx.tokens_resposta(compor_resposta(rng, g, intencao, ctx, atividade))
        if len(resposta) <= sq.MAX_RESPOSTA:
            return Exemplo(ts, ctx.tokens, tuple(fala), intencao, atividade, tuple(resposta), origem)
    raise ValueError(f"não consegui gerar resposta curta para a intenção {intencao!r}; encurte as frases da gramática")


def _dt_cobertura(dia: int, hora: int, minuto: int) -> datetime:
    base = datetime.combine(SEGUNDA_DE_REFERENCIA + timedelta(days=dia), datetime.min.time())
    return base.replace(hour=hora, minute=minuto)


def construir_corpus(leituras, cfg: dict, rotina: ro.Rotina, g: dict, relatos: Sequence[Tuple[int, str]] = (),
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
    return corpus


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
