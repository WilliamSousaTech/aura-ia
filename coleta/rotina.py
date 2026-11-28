"""Rotina semanal e atividade atual: lógica pura, sem rede, sem relógio escondido.

Toda função recebe o instante (`dt`) como parâmetro; quem chama decide se é `datetime.now(FUSO_LOCAL)`
ou um instante qualquer. Por isso tudo aqui é testável sem esperar o relógio.

A rotina fica em `rotina.yaml` (blocos por dia da semana). Os avisos que o usuário dá na página
("estou na academia") entram como lista de (ts_utc, atividade). Regras da atividade atual:
  1. Vale o último aviso, se (a) não tem mais que `aviso_validade_h` horas e (b) nenhum bloco da rotina
     COMEÇOU depois dele. Ex.: aviso "estudo" às 11h30 deixa de valer às 13h, quando começa "se_arrumar".
  2. Senão vale o bloco da rotina que cobre o horário.
  3. Senão é "livre".
Fim de bloco não cancela aviso, só início de bloco.

Horários no YAML SEMPRE entre aspas ("13:30"): sem aspas o YAML lê 13:30 como o número 810.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import yaml

# Fortaleza não tem horário de verão: deslocamento fixo (mesmo valor de baixar_firebase.FUSO_LOCAL).
FUSO_LOCAL = timezone(timedelta(hours=-3), "UTC-3")
DIAS = ("seg", "ter", "qua", "qui", "sex", "sab", "dom")   # índice = datetime.weekday()
MIN_DIA = 24 * 60
ATIVIDADE_LIVRE = "livre"
ORIGEM_AVISO, ORIGEM_ROTINA, ORIGEM_LIVRE = "aviso", "rotina", "livre"
CAMINHO_PADRAO = "rotina.yaml"

_ALIAS_DIAS = {"sáb": "sab"}
_SLUG = re.compile(r"^[a-z0-9_]+$")
_HORA = re.compile(r"^(\d{1,2}):(\d{2})$")


@dataclass(frozen=True)
class Bloco:
    dia: int           # 0 = segunda ... 6 = domingo
    inicio_min: int    # minutos desde 00:00 (inclusivo)
    fim_min: int       # exclusivo; 1440 = meia-noite
    atividade: str


@dataclass(frozen=True)
class Rotina:
    blocos: Tuple[Bloco, ...]
    aviso_validade_h: float = 4.0


# ======================================================================================
# Leitura e validação da configuração
# ======================================================================================
def _um_dia(token: str) -> int:
    t = token.strip().lower()
    t = _ALIAS_DIAS.get(t, t)
    if t not in DIAS:
        raise ValueError(f"dia inválido: {token!r} (use {', '.join(DIAS)})")
    return DIAS.index(t)


def parse_dias(valor) -> List[int]:
    """'seg-sex', 'sab,dom', 'sab-seg' (dá a volta na semana) ou uma lista disso -> [0..6] ordenado, sem repetir."""
    if isinstance(valor, str):
        partes = [valor]
    elif isinstance(valor, (list, tuple)):
        partes = list(valor)
    else:
        raise ValueError("'dias' deve ser texto (ex.: \"seg-sex\") ou uma lista")
    dias: List[int] = []
    for parte in partes:
        if not isinstance(parte, str):
            raise ValueError(f"'dias' tem um item que não é texto: {parte!r}")
        for item in parte.split(","):
            item = item.strip()
            if not item:
                continue
            if "-" in item:
                primeiro, ultimo = (_um_dia(x) for x in item.split("-", 1))
                i = primeiro
                while True:
                    dias.append(i)
                    if i == ultimo:
                        break
                    i = (i + 1) % 7
            else:
                dias.append(_um_dia(item))
    if not dias:
        raise ValueError("'dias' está vazio")
    return sorted(set(dias))


def parse_hora(valor, permitir_24: bool = False) -> int:
    """'13:30' -> 810. Só aceita texto: o YAML sem aspas vira número e daria horário errado em silêncio."""
    if not isinstance(valor, str):
        raise ValueError(f"horário {valor!r} não é texto: escreva entre aspas, por exemplo \"13:30\"")
    m = _HORA.match(valor.strip())
    if not m:
        raise ValueError(f"horário inválido: {valor!r} (use HH:MM)")
    h, mi = int(m.group(1)), int(m.group(2))
    if mi > 59 or h > 24 or (h == 24 and not (permitir_24 and mi == 0)):
        raise ValueError(f"horário fora do intervalo: {valor!r}")
    return h * 60 + mi


def _fmt(minutos: int) -> str:
    return f"{minutos // 60:02d}:{minutos % 60:02d}"


def _blocos_do_item(item) -> List[Bloco]:
    if not isinstance(item, dict):
        raise ValueError("cada bloco deve ter dias, inicio, fim e atividade")
    for campo in ("dias", "inicio", "fim", "atividade"):
        if campo not in item:
            raise ValueError(f"falta o campo '{campo}'")
    atividade = item["atividade"]
    if not isinstance(atividade, str) or not _SLUG.match(atividade):
        raise ValueError(f"atividade {atividade!r} inválida: use minúsculas, números e _ (ex.: se_arrumar)")
    dias = parse_dias(item["dias"])
    ini = parse_hora(item["inicio"])
    fim = parse_hora(item["fim"], permitir_24=True)
    if fim == ini:
        raise ValueError(f"início e fim iguais ({_fmt(ini)})")
    if fim == 0:          # "22:00" até "00:00" = até a meia-noite
        fim = MIN_DIA
    blocos: List[Bloco] = []
    for d in dias:
        if fim > ini:
            blocos.append(Bloco(d, ini, fim, atividade))
        else:             # atravessa a meia-noite: parte no dia e parte no dia seguinte
            blocos.append(Bloco(d, ini, MIN_DIA, atividade))
            blocos.append(Bloco((d + 1) % 7, 0, fim, atividade))
    return blocos


def _checar_sobreposicao(blocos: Sequence[Bloco]) -> None:
    por_dia: Dict[int, List[Bloco]] = {}
    for b in blocos:
        por_dia.setdefault(b.dia, []).append(b)
    for dia, lista in por_dia.items():
        lista = sorted(lista, key=lambda b: b.inicio_min)
        for a, b in zip(lista, lista[1:]):
            if b.inicio_min < a.fim_min:
                raise ValueError(
                    f"blocos se sobrepõem na {DIAS[dia]}: {a.atividade} ({_fmt(a.inicio_min)}-{_fmt(a.fim_min)}) "
                    f"e {b.atividade} ({_fmt(b.inicio_min)}-{_fmt(b.fim_min)})")


def carregar_rotina(dados) -> Rotina:
    """Valida o conteúdo do rotina.yaml (já lido como dicionário) e devolve a Rotina."""
    if not isinstance(dados, dict):
        raise ValueError("rotina: o arquivo deve ter 'blocos' (e, opcionalmente, 'aviso_validade_h')")
    validade = dados.get("aviso_validade_h", 4)
    if isinstance(validade, bool) or not isinstance(validade, (int, float)) or not (0 < validade <= 48):
        raise ValueError(f"aviso_validade_h inválido: {validade!r} (use um número de horas entre 0 e 48)")
    brutos = dados.get("blocos", [])
    if not isinstance(brutos, list):
        raise ValueError("'blocos' deve ser uma lista")
    blocos: List[Bloco] = []
    for n, item in enumerate(brutos, start=1):
        try:
            blocos.extend(_blocos_do_item(item))
        except ValueError as e:
            raise ValueError(f"bloco {n}: {e}") from None
    _checar_sobreposicao(blocos)
    blocos.sort(key=lambda b: (b.dia, b.inicio_min))
    return Rotina(tuple(blocos), float(validade))


def ler_rotina(caminho: str = CAMINHO_PADRAO) -> Rotina:
    with open(caminho, encoding="utf-8") as f:
        try:
            dados = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"{caminho}: YAML inválido ({e})") from None
    try:
        return carregar_rotina(dados)
    except ValueError as e:
        raise ValueError(f"{caminho}: {e}") from None


# ======================================================================================
# Consultas
# ======================================================================================
def _local(dt: datetime) -> datetime:
    """Sem fuso = já é hora local; com fuso = converte para UTC-3."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=FUSO_LOCAL)
    return dt.astimezone(FUSO_LOCAL)


def periodo_do_dia(dt: datetime) -> str:
    h = _local(dt).hour
    if h < 5:
        return "madrugada"
    if h < 12:
        return "manha"
    if h < 18:
        return "tarde"
    return "noite"


def _na_rotina(rotina: Rotina, dia: int, minuto: int) -> Optional[str]:
    for b in rotina.blocos:
        if b.dia == dia and b.inicio_min <= minuto < b.fim_min:
            return b.atividade
    return None


def atividade_na_rotina(rotina: Rotina, dt: datetime) -> Optional[str]:
    """Atividade que a rotina prevê para o instante (None = nada previsto)."""
    d = _local(dt)
    return _na_rotina(rotina, d.weekday(), d.hour * 60 + d.minute)


def _inicios_reais(rotina: Rotina, primeiro_dia: date, n_dias: int) -> Iterator[Tuple[datetime, str]]:
    """Inícios de bloco em ordem de tempo. Pula o 'início' que é só a continuação do mesmo bloco
    (uma atividade que atravessa a meia-noite, ou dois blocos seguidos da mesma atividade)."""
    for k in range(n_dias):
        dia = primeiro_dia + timedelta(days=k)
        wd = dia.weekday()
        meia_noite = datetime(dia.year, dia.month, dia.day, tzinfo=FUSO_LOCAL)
        for b in rotina.blocos:
            if b.dia != wd:
                continue
            antes = _na_rotina(rotina, wd, b.inicio_min - 1) if b.inicio_min > 0 else _na_rotina(rotina, (wd - 1) % 7, MIN_DIA - 1)
            if antes == b.atividade:
                continue
            yield meia_noite + timedelta(minutes=b.inicio_min), b.atividade


def proxima_atividade(rotina: Rotina, dt: datetime, horizonte_dias: int = 7) -> Optional[Tuple[str, int]]:
    """(atividade, minutos até começar) do próximo início de bloco, ou None. Minutos arredondados para cima."""
    d = _local(dt)
    for inicio, atividade in _inicios_reais(rotina, d.date(), horizonte_dias + 1):
        if inicio > d:
            return atividade, math.ceil((inicio - d).total_seconds() / 60)
    return None


def _bloco_comecou_entre(rotina: Rotina, depois_de: datetime, ate: datetime) -> bool:
    n_dias = (ate.date() - depois_de.date()).days + 1
    return any(depois_de < inicio <= ate for inicio, _ in _inicios_reais(rotina, depois_de.date(), n_dias))


def atividade_efetiva(rotina: Rotina, avisos: Iterable[Tuple[int, str]], dt: datetime) -> Tuple[str, str]:
    """(atividade, origem) do instante. Origem: 'aviso', 'rotina' ou 'livre'. Avisos no futuro são ignorados."""
    d = _local(dt)
    agora_ts = d.timestamp()
    validos = [(ts, a) for ts, a in avisos if ts <= agora_ts]
    if validos:
        ts, atividade = max(validos)
        idade_s = agora_ts - ts
        aviso_dt = datetime.fromtimestamp(ts, tz=FUSO_LOCAL)
        if idade_s <= rotina.aviso_validade_h * 3600 and not _bloco_comecou_entre(rotina, aviso_dt, d):
            return atividade, ORIGEM_AVISO
    prevista = atividade_na_rotina(rotina, d)
    if prevista is not None:
        return prevista, ORIGEM_ROTINA
    return ATIVIDADE_LIVRE, ORIGEM_LIVRE


def contexto_rotina(rotina: Rotina, avisos: Iterable[Tuple[int, str]], dt: datetime) -> dict:
    """Campos que entram no contexto do modelo: quando é, o que está acontecendo e o que vem a seguir."""
    d = _local(dt)
    atividade, origem = atividade_efetiva(rotina, avisos, d)
    proxima = proxima_atividade(rotina, d)
    return {
        "dia_semana": DIAS[d.weekday()],
        "hora_local": d.strftime("%H:%M"),
        "periodo": periodo_do_dia(d),
        "atividade": atividade,
        "origem": origem,
        "proxima": proxima[0] if proxima else None,
        "minutos_ate_proxima": proxima[1] if proxima else None,
    }
