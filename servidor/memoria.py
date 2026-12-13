"""Memória da Aura: transforma a FICHA que o modelo extraiu em algo para guardar, e responde consultas.

Isto é ENGENHARIA DE APLICAÇÃO, não pesos da rede:
  - a rede neural decide a intenção e extrai a ficha (dia, período, hora e ponteiros <cN> para palavras da frase);
  - este módulo copia as palavras apontadas, formata o texto e consulta o que já foi guardado (Firebase /memoria).
Nada aqui depende de FastAPI nem do Firebase: recebe e devolve dicionários simples.

Formato guardado em /memoria:
  eventos/<id>:     {"oque": "igreja", "data": "2026-11-28", "periodo": "tarde", "hora": null, "criado_ts": ...}
  professores/<id>: {"materia": "MLOps", "prof": "Gabriel", "criado_ts": ...}
  aulas/<id>:       {"materia": "Cálculo", "dia": "seg", "periodo": "noite", "hora": 19, "criado_ts": ...}
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional, Sequence

from coleta import rotina as ro
from ia import contexto as c
from ia import texto as tx

DIAS = ro.DIAS                                       # ("seg", ..., "dom"), segunda = 0
NOME_DIA = {"seg": "segunda", "ter": "terça", "qua": "quarta", "qui": "quinta", "sex": "sexta", "sab": "sábado",
            "dom": "domingo"}
NOME_PERIODO = {"manha": "de manhã", "tarde": "à tarde", "noite": "à noite"}
TIPOS = ("eventos", "professores", "aulas")
MAX_TEXTO = 60
NAO_SEI = ("Ainda não sei isso. Você pode me ensinar, por exemplo: \"meu professor de MLOps é o Gabriel\" ou "
           "\"tenho aula de cálculo toda segunda às 19h\".")
_RE_CAMPO = re.compile(r"^[\wÀ-ÿ .'-]{1,60}$")


def _norm(texto: str) -> str:
    sem = "".join(ch for ch in unicodedata.normalize("NFKD", str(texto).lower()) if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[a-z0-9]+", sem))


# ======================================================================================
# Ficha -> estrutura
# ======================================================================================
# v1.1: o que a pessoa vai fazer nunca começa com preposição ("de cálculo", "com a família", "do projeto"). Se o
# modelo apontou a partir da preposição, o servidor inclui a palavra anterior ("prova de cálculo"), desde que ela
# não seja o verbo ou o lugar da frase ("tenho", "vou na"...).
_PREPOSICOES_INICIO = frozenset({"de", "do", "da", "dos", "das", "com", "e"})
_NAO_INCLUIR_ANTES = frozenset({"tenho", "vou", "irei", "ir", "ter", "preciso", "na", "no", "pra", "para", "ao", "a",
                                "o", "que", "hoje", "amanha", "aura", "ai", "olha", "lembra", "anota", "h"})
# Um plano precisa dizer QUANDO ("hoje", "amanhã", "sexta", "às 19h"...). Sem isso não é plano: não propõe guardar.
_PALAVRAS_DE_TEMPO = frozenset({"hoje", "amanha", "depois", "tarde", "noite", "manha", "cedo", "daqui", "segunda",
                                "terca", "quarta", "quinta", "sexta", "sabado", "domingo", "semana", "madrugada"})
_RE_HORA = re.compile(r"^\d{1,2}(h|hs|horas?)?$")


def tem_tempo(texto) -> bool:
    """True se a frase diz quando: uma palavra de tempo ou uma hora ("19h", "as 10")."""
    return any(t in _PALAVRAS_DE_TEMPO or _RE_HORA.fullmatch(t) for t in _norm(texto).split())


def ler_ficha(ficha: Sequence[str], originais: Sequence[str]) -> dict:
    """{dia, rep, periodo, hora, oque, materia, prof} a partir dos tokens da ficha e das palavras originais."""
    r: Dict[str, object] = {"dia": None, "rep": False, "periodo": None, "hora": None, "oque": None, "materia": None,
                            "prof": None}
    campo = None
    inicio_oque = None
    pedacos: Dict[str, List[str]] = {}
    for t in ficha:
        if t.startswith("f_dia_"):
            r["dia"], campo = t[6:], None
        elif t == "f_rep":
            r["rep"], campo = True, None
        elif t.startswith("f_per_"):
            r["periodo"], campo = t[6:], None
        elif t.startswith("f_h_"):
            r["hora"], campo = int(t[4:]), None
        elif t in c.CAMPOS_FICHA:
            campo = t[2:]
            pedacos.setdefault(campo, [])
        elif t in c.COPIAS and campo is not None:
            i = c.COPIAS.index(t)
            if i < len(originais):
                if campo == "oque" and not pedacos[campo]:
                    inicio_oque = i
                pedacos[campo].append(originais[i])
    oque = pedacos.get("oque") or []
    if (len(oque) > 1 and inicio_oque and _norm(oque[0]) in _PREPOSICOES_INICIO and tx.nome_util(oque[1:])
            and _norm(originais[inicio_oque - 1]) not in _NAO_INCLUIR_ANTES):
        oque.insert(0, originais[inicio_oque - 1])
    for k, palavras in pedacos.items():
        if palavras:
            r[k] = " ".join(palavras)[:MAX_TEXTO]
    return r


def _data_do_dia(dia: Optional[str], hoje: date) -> date:
    if dia in (None, "hoje"):
        return hoje
    if dia == "amanha":
        return hoje + timedelta(days=1)
    alvo = DIAS.index(dia)
    return hoje + timedelta(days=(alvo - hoje.weekday()) % 7)


def proposta(intencao: str, ficha: Sequence[str], texto: str, hoje: date, criado_ts: int) -> Optional[dict]:
    """O que a Aura propõe guardar (a pessoa confirma antes). None se a ficha não tem o mínimo necessário."""
    f = ler_ficha(ficha, tx.palavras_originais(texto))
    for campo in ("oque", "materia", "prof"):           # "de", "hoje", "as 19" não são nome de nada: descarta
        if f[campo] is not None and not tx.nome_util(f[campo]):
            f[campo] = None
    if intencao == "plano" and f["oque"] and tem_tempo(texto):
        return {"tipo": "eventos", "item": {"oque": f["oque"], "data": _data_do_dia(f["dia"], hoje).isoformat(),
                                            "periodo": f["periodo"], "hora": f["hora"], "criado_ts": criado_ts}}
    if intencao == "ensinar" and f["materia"] and f["prof"]:
        return {"tipo": "professores", "item": {"materia": f["materia"], "prof": f["prof"], "criado_ts": criado_ts}}
    if intencao == "ensinar" and f["materia"] and f["dia"] in DIAS:
        return {"tipo": "aulas", "item": {"materia": f["materia"], "dia": f["dia"], "periodo": f["periodo"],
                                          "hora": f["hora"], "criado_ts": criado_ts}}
    return None


def validar(p) -> dict:
    """Confere uma proposta vinda do celular antes de gravar (o cliente pode mandar qualquer coisa)."""
    if not isinstance(p, dict) or p.get("tipo") not in TIPOS or not isinstance(p.get("item"), dict):
        raise ValueError("proposta inválida")
    item, tipo = p["item"], p["tipo"]
    texto_ok = lambda v: (isinstance(v, str) and _RE_CAMPO.fullmatch(v.strip()) is not None    # noqa: E731
                          and tx.nome_util(v))
    hora_ok = item.get("hora") is None or (isinstance(item.get("hora"), int) and 0 <= item["hora"] <= 23)
    per_ok = item.get("periodo") in (None, *c.PERIODOS_FICHA)
    if tipo == "eventos":
        ok = texto_ok(item.get("oque")) and isinstance(item.get("data"), str) and hora_ok and per_ok
        try:
            date.fromisoformat(item.get("data", ""))
        except ValueError:
            ok = False
        campos = ("oque", "data", "periodo", "hora")
    elif tipo == "professores":
        ok = texto_ok(item.get("materia")) and texto_ok(item.get("prof"))
        campos = ("materia", "prof")
    else:
        ok = texto_ok(item.get("materia")) and item.get("dia") in DIAS and hora_ok and per_ok
        campos = ("materia", "dia", "periodo", "hora")
    if not ok:
        raise ValueError("proposta inválida")
    limpo = {k: (item.get(k).strip() if isinstance(item.get(k), str) else item.get(k)) for k in campos}
    return {"tipo": tipo, "item": limpo}


# ======================================================================================
# Texto para mostrar
# ======================================================================================
def _quando(data_iso: Optional[str], dia: Optional[str], periodo, hora, hoje: date, rep: bool = False) -> str:
    partes = []
    if data_iso:
        d = date.fromisoformat(data_iso)
        partes.append("hoje" if d == hoje else "amanhã" if d == hoje + timedelta(days=1)
                      else f"{NOME_DIA[DIAS[d.weekday()]]} ({d.day:02d}/{d.month:02d})")
    elif dia:
        partes.append(("toda " if dia not in ("sab", "dom") else "todo ") + NOME_DIA[dia] if rep else NOME_DIA[dia])
    if hora is not None:
        partes.append(f"às {hora}h")
    elif periodo:
        partes.append(NOME_PERIODO.get(periodo, periodo))
    return " ".join(partes)


def formatar(p: dict, hoje: date) -> str:
    item = p["item"]
    if p["tipo"] == "eventos":
        return f"{item['oque']}, {_quando(item['data'], None, item.get('periodo'), item.get('hora'), hoje)}"
    if p["tipo"] == "professores":
        return f"o professor de {item['materia']} é {item['prof']}"
    return f"aula de {item['materia']} {_quando(None, item['dia'], item.get('periodo'), item.get('hora'), hoje, True)}"


# ======================================================================================
# Consultas
# ======================================================================================
def _itens(memoria: Optional[dict], tipo: str) -> List[dict]:
    bloco = (memoria or {}).get(tipo) or {}
    itens = bloco.values() if isinstance(bloco, dict) else bloco
    return [x for x in itens if isinstance(x, dict)]


def _mesma_materia(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    return bool(a) and bool(b) and (a == b or a in b or b in a)


def _nome_slug(slug: str) -> str:
    return slug.replace("_", " ")


def _validos(itens: List[dict], *campos: str) -> List[dict]:
    """Só os itens guardados cujo texto é nome de alguma coisa (protege de lixo já gravado, como "hoje, hoje")."""
    return [x for x in itens if all(isinstance(x.get(k), str) and tx.nome_util(x[k]) for k in campos)]


def _hora_de(hhmm) -> Optional[int]:
    try:
        return int(str(hhmm).split(":")[0])
    except (TypeError, ValueError):
        return None


HORAS_PERIODO = {"manha": (6, 12), "tarde": (12, 18), "noite": (18, 24)}


def _do_dia(dia: str, data: date, memoria: dict, semana_rotina: dict, hoje: date, nome=_nome_slug,
            hora: Optional[int] = None, periodo: Optional[str] = None) -> List[str]:
    """O que o dia tem: blocos da rotina + aulas + eventos. Com `hora`, só o que acontece naquela hora; com
    `periodo` (manha/tarde/noite), só o que acontece naquele período."""
    blocos = [b for b in (semana_rotina or {}).get(dia, []) if b.get("atividade") not in (None, "livre", "dormir")]
    aulas = [a for a in _validos(_itens(memoria, "aulas"), "materia") if a.get("dia") == dia]
    eventos = [e for e in _validos(_itens(memoria, "eventos"), "oque") if e.get("data") == data.isoformat()]
    if hora is not None:
        per = c.periodo_de_hora(hora)
        dentro = lambda ini, fim: ini is not None and fim is not None and ini <= hora < (fim if fim > ini else 24)  # noqa: E731
        blocos = [b for b in blocos if dentro(_hora_de(b.get("inicio")), _hora_de(b.get("fim")))]
        aulas = [a for a in aulas if a.get("hora") == hora or (a.get("hora") is None and a.get("periodo") == per)]
        eventos = [e for e in eventos if e.get("hora") == hora or (e.get("hora") is None and e.get("periodo") == per)]
    elif periodo in HORAS_PERIODO:
        ps, pe = HORAS_PERIODO[periodo]
        no_periodo = lambda h: h is not None and ps <= h < pe                                         # noqa: E731
        cruza = lambda ini, fim: ini is not None and fim is not None and ini < pe and (fim if fim > ini else 24) > ps  # noqa: E731
        blocos = [b for b in blocos if cruza(_hora_de(b.get("inicio")), _hora_de(b.get("fim")))]
        aulas = [a for a in aulas if no_periodo(a.get("hora")) or (a.get("hora") is None and a.get("periodo") == periodo)]
        eventos = [e for e in eventos if no_periodo(e.get("hora")) or (e.get("hora") is None and e.get("periodo") == periodo)]
    itens = [f"{nome(b['atividade'])} {b['inicio']}–{b['fim']}" for b in blocos]
    itens += [formatar({"tipo": "aulas", "item": a}, hoje).replace(" toda ", " ").replace(" todo ", " ") for a in aulas]
    itens += [f"{e['oque']}{' ' + _quando(None, None, e.get('periodo'), e.get('hora'), hoje) if e.get('periodo') or e.get('hora') is not None else ''}"
              for e in eventos]
    return itens


def consulta(intencao: str, ficha: Sequence[str], texto: str, memoria: Optional[dict], semana_rotina: Optional[dict],
             hoje: date, nome=_nome_slug) -> Optional[str]:
    """Texto para o marcador <info>. None = a Aura ainda não sabe (o servidor diz isso e ensina como ensinar)."""
    f = ler_ficha(ficha, tx.palavras_originais(texto))
    memoria = memoria or {}
    if intencao == "semana":
        if f["dia"] or f["hora"] is not None:
            data = _data_do_dia(f["dia"], hoje)
            dia = DIAS[data.weekday()]
            rotulo = "hoje" if data == hoje else "amanhã" if data == hoje + timedelta(days=1) else NOME_DIA[dia]
            if f["hora"] is not None:
                itens = _do_dia(dia, data, memoria, semana_rotina, hoje, nome, f["hora"])
                quando = f"{rotulo} às {f['hora']}h"
                return f"{quando} você tem: " + "; ".join(itens) if itens else \
                    f"{quando} não tem nada marcado na rotina: é tempo livre"
            if f["periodo"] in HORAS_PERIODO:
                itens = _do_dia(dia, data, memoria, semana_rotina, hoje, nome, periodo=f["periodo"])
                quando = f"{rotulo} {NOME_PERIODO.get(f['periodo'], f['periodo'])}"
                return f"{quando} você tem: " + "; ".join(itens) if itens else f"{quando} não tem nada marcado"
            itens = _do_dia(dia, data, memoria, semana_rotina, hoje, nome)
            return f"{rotulo} você tem: " + "; ".join(itens) if itens else f"{rotulo} não tem nada marcado"
        linhas = []
        for k in range(7):
            data = hoje + timedelta(days=k)
            itens = _do_dia(DIAS[data.weekday()], data, memoria, semana_rotina, hoje, nome)
            if itens:
                linhas.append(f"{NOME_DIA[DIAS[data.weekday()]]}: " + ", ".join(itens))
        return "; ".join(linhas) if linhas else None
    if intencao == "perguntar_fato":
        profs = _validos(_itens(memoria, "professores"), "materia", "prof")
        aulas = _validos(_itens(memoria, "aulas"), "materia")
        if f["materia"]:
            achou = [f"o professor de {p['materia']} é {p['prof']}" for p in profs if _mesma_materia(p["materia"], f["materia"])]
            achou += [formatar({"tipo": "aulas", "item": a}, hoje) for a in aulas if _mesma_materia(a["materia"], f["materia"])]
            return "; ".join(achou) if achou else None
        if "materia" in _norm(texto) or "disciplina" in _norm(texto):
            nomes = sorted({x["materia"] for x in profs + aulas})
            return "suas matérias são " + ", ".join(nomes) if nomes else None
        lista = [f"{p['materia']}: {p['prof']}" for p in profs]
        return "seus professores são " + "; ".join(lista) if lista else None
    return None


def atividade_planejada(memoria: Optional[dict], hoje: date, periodo_atual: str, validas: Iterable[str],
                        nome_de=lambda s: s) -> Optional[str]:
    """Se a pessoa planejou para AGORA (hoje, neste período) algo que é uma atividade conhecida, devolve o slug."""
    por_nome = {}
    for slug in validas:
        por_nome[_norm(slug.replace("_", " "))] = slug
        por_nome[_norm(nome_de(slug))] = slug
    for e in _validos(_itens(memoria, "eventos"), "oque"):
        if e.get("data") == hoje.isoformat() and e.get("periodo") == periodo_atual:
            slug = por_nome.get(_norm(e.get("oque", "")))
            if slug:
                return slug
    return None
