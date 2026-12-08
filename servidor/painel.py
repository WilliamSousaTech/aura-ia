"""Painel: o histórico dos sensores e da rotina resumido em números prontos para desenhar.

Lógica pura (sem FastAPI, sem Firebase, sem relógio): recebe as leituras e os avisos já baixados e devolve um
dicionário JSON. O servidor só busca os dados e chama `montar_painel`; a página só desenha.

O que sai (janela padrão: as últimas 7 x 24 horas, em horas cheias do fuso local):
    resumo        quantas leituras, cobertura (horas com pelo menos uma leitura), mín/média/máx de temperatura e umidade
    serie         uma entrada por hora: média de temperatura, umidade e luz (None quando o sensor não mandou nada)
    mapa_luz      luz média por dia da semana x hora (7 x 24), para ver o "ritmo" do quarto
    atividades    para cada atividade da rotina: horas planejadas na janela, avisos dados e o clima médio do quarto
                  enquanto ela estava prevista
    aderencia     dos avisos dados, quantos caíram no horário que a rotina previa para aquela atividade

Decisões:
- Médias simples por hora: o ESP32 manda uma leitura a cada ~2 min, então cada hora tem ~30 pontos.
- Hora sem leitura é None (nunca zero): um buraco no gráfico é honesto, um zero inventaria um quarto gelado.
- O DHT11 erra cerca de ±2 °C e ±5 %: o aviso de incerteza vai junto na resposta, a página mostra.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from coleta import rotina as ro

DIAS_PADRAO = 7
PASSO_ROTINA_MIN = 5         # resolução usada para somar as horas planejadas da rotina
AVISO_INCERTEZA = (
    "Dados de um único quarto, medidos por um DHT11 (erro de cerca de ±2 °C e ±5 % de umidade) e um LDR sem "
    "calibração. Horas sem leitura ficam em branco. É um protótipo em uso pessoal, não um instrumento de medição."
)


def _r1(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), 1)


def _media(valores: Sequence[float]) -> Optional[float]:
    return sum(valores) / len(valores) if valores else None


def _faixa(valores: Sequence[float]) -> Optional[dict]:
    if not valores:
        return None
    return {"min": _r1(min(valores)), "media": _r1(_media(valores)), "max": _r1(max(valores))}


def janela(agora: datetime, dias: int = DIAS_PADRAO) -> Tuple[datetime, datetime]:
    """(início, fim) em horas cheias do fuso local. O fim é o começo da próxima hora, então a hora atual entra."""
    if agora.tzinfo is None:
        raise ValueError("agora precisa ter fuso horário")
    if isinstance(dias, bool) or not isinstance(dias, int) or not 1 <= dias <= 31:
        raise ValueError("dias precisa ser um inteiro de 1 a 31")
    local = agora.astimezone(ro.FUSO_LOCAL)
    fim = local.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    return fim - timedelta(days=dias), fim


def _horas_planejadas(rotina: ro.Rotina, inicio: datetime, fim: datetime) -> Dict[str, float]:
    passos: Dict[str, int] = {}
    t = inicio
    while t < fim:
        atividade = ro.atividade_na_rotina(rotina, t)
        if atividade is not None:
            passos[atividade] = passos.get(atividade, 0) + 1
        t += timedelta(minutes=PASSO_ROTINA_MIN)
    return {a: n * PASSO_ROTINA_MIN / 60 for a, n in passos.items()}


def montar_painel(leituras: Iterable, avisos: Iterable[Tuple[int, str]], rotina: ro.Rotina, agora: datetime,
                  dias: int = DIAS_PADRAO) -> dict:
    """Resume `leituras` (objetos com ts, temp_c, umid_pct, ldr) e `avisos` [(ts, atividade)] na janela."""
    inicio, fim = janela(agora, dias)
    t0, t1 = int(inicio.timestamp()), int(fim.timestamp())
    n_horas = dias * 24

    # ---------------------------------------------------------------- série por hora
    baldes: List[List] = [[] for _ in range(n_horas)]
    for lt in leituras:
        if t0 <= lt.ts < t1:
            baldes[(lt.ts - t0) // 3600].append(lt)
    serie = []
    temps: List[float] = []
    umids: List[float] = []
    for i, balde in enumerate(baldes):
        temps.extend(x.temp_c for x in balde)
        umids.extend(x.umid_pct for x in balde)
        serie.append({
            "ts": t0 + i * 3600,
            "n": len(balde),
            "temp": _r1(_media([x.temp_c for x in balde])),
            "umid": _r1(_media([x.umid_pct for x in balde])),
            "luz": None if not balde else round(_media([x.ldr for x in balde])),
        })
    no_periodo = [x for b in baldes for x in b]

    # ---------------------------------------------------------------- mapa de luz (dia da semana x hora)
    soma = [[0.0] * 24 for _ in range(7)]
    conta = [[0] * 24 for _ in range(7)]
    for lt in no_periodo:
        d = datetime.fromtimestamp(lt.ts, tz=ro.FUSO_LOCAL)
        soma[d.weekday()][d.hour] += lt.ldr
        conta[d.weekday()][d.hour] += 1
    mapa = [[None if conta[w][h] == 0 else round(soma[w][h] / conta[w][h]) for h in range(24)] for w in range(7)]

    # ---------------------------------------------------------------- atividades e clima durante cada uma
    planejadas = _horas_planejadas(rotina, inicio, fim)
    planejadas[ro.ATIVIDADE_LIVRE] = max(0.0, n_horas - sum(planejadas.values()))   # o que a rotina não ocupa
    avisos_ok = sorted((int(ts), a) for ts, a in avisos if t0 <= ts < t1)
    clima: Dict[str, Dict[str, List[float]]] = {}
    for lt in no_periodo:
        atividade = ro.atividade_na_rotina(rotina, datetime.fromtimestamp(lt.ts, tz=ro.FUSO_LOCAL)) or ro.ATIVIDADE_LIVRE
        c = clima.setdefault(atividade, {"temp": [], "luz": []})
        c["temp"].append(lt.temp_c)
        c["luz"].append(lt.ldr)
    contagem: Dict[str, int] = {}
    no_horario: Dict[str, int] = {}
    for ts, a in avisos_ok:
        contagem[a] = contagem.get(a, 0) + 1
        if ro.atividade_na_rotina(rotina, datetime.fromtimestamp(ts, tz=ro.FUSO_LOCAL)) == a:
            no_horario[a] = no_horario.get(a, 0) + 1
    nomes = sorted(set(planejadas) | set(contagem) | set(clima), key=lambda a: (-planejadas.get(a, 0.0), a))
    atividades = []
    for a in nomes:
        c = clima.get(a, {"temp": [], "luz": []})
        atividades.append({
            "atividade": a,
            "horas_planejadas": round(planejadas.get(a, 0.0), 1),
            "avisos": contagem.get(a, 0),
            "avisos_no_horario": no_horario.get(a, 0),
            "temp_media": _r1(_media(c["temp"])),
            "luz_media": None if not c["luz"] else round(_media(c["luz"])),
            "leituras": len(c["temp"]),
        })
    total_no_horario = sum(no_horario.values())

    horas_com_dado = sum(1 for b in baldes if b)
    return {
        "inicio_ts": t0,
        "fim_ts": t1,
        "dias": dias,
        "fuso": "UTC-3",
        "aviso": AVISO_INCERTEZA,
        "resumo": {
            "leituras": len(no_periodo),
            "horas_com_dado": horas_com_dado,
            "horas_total": n_horas,
            "cobertura_pct": round(100 * horas_com_dado / n_horas, 1),
            "temp": _faixa(temps),
            "umid": _faixa(umids),
            "ultima_ts": max((x.ts for x in no_periodo), default=None),
        },
        "serie": serie,
        "mapa_luz": {"dias": list(ro.DIAS), "valores": mapa},
        "atividades": atividades,
        "aderencia": {
            "avisos": len(avisos_ok),
            "no_horario": total_no_horario,
            "pct": None if not avisos_ok else round(100 * total_no_horario / len(avisos_ok), 1),
        },
    }
