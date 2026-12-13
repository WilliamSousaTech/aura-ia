"""Engenharia de dados da Aura: RAW -> PROCESSED -> CURATED, com validações e manifesto.

    Firebase (fonte) --baixar_firebase--> data/raw/        (imutável: cópia do que o ESP32 e o celular gravaram)
                     --preparar---------> data/processed/  (validado, sem duplicados, fora de faixa removido)
                                      --> data/curated/    (exemplos de treino/validação/teste + manifest.json)

Uso:  python -m coleta.preparar            (lê params.yaml, se existir)
Processamento em LOTE (batch): o modelo é retreinado de tempos em tempos; não precisa de streaming porque a
resposta ao vivo usa só a leitura mais recente, e o treino ganha pouco com segundos de atraso.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from coleta import rotina as ro
from coleta.baixar_firebase import COLUNAS, COLUNAS_ATIVIDADES, Leitura, escrever_csv, escrever_csv_atividades

RAW, PROCESSED, CURATED = Path("data/raw"), Path("data/processed"), Path("data/curated")
# Faixas fisicamente possíveis no quarto (fora disso é falha de leitura, não clima).
FAIXAS = {"temp_c": (0.0, 60.0), "umid_pct": (0.0, 100.0), "ldr": (0, 4095)}
SALTO_TEMP = 5.0         # °C entre leituras seguidas (< 3 min) = suspeito; é contado, não removido
BURACO_S = 90            # intervalo maior que isso entre leituras = buraco
PARAMS_PADRAO = {"semente": 42, "n_treino": 6000, "n_validacao": 600, "n_teste": 600, "n_cobertura": 3000,
                 "leituras": "raw", "dias_sinteticos": 14}
ORIGENS_LEITURAS = ("raw", "sinteticas")


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 16), b""):
            h.update(bloco)
    return h.hexdigest()


# ======================================================================================
# RAW -> PROCESSED
# ======================================================================================
def validar_leituras(caminho: Path) -> Tuple[List[Leitura], dict]:
    """Lê o CSV bruto linha a linha e separa o que é aproveitável. Nunca altera o arquivo RAW."""
    q = {"linhas_brutas": 0, "esquema_ok": False, "invalidas": 0, "nao_numericas": 0, "fora_de_faixa": 0,
         "duplicadas": 0, "fora_de_ordem": 0, "saltos_suspeitos_temp": 0, "buracos": 0, "maior_buraco_s": 0}
    if not caminho.exists():
        raise ValueError(f"{caminho} não existe: rode antes  python -m coleta.baixar_firebase")
    vistas: Dict[int, Leitura] = {}
    ultimo_ts = None
    with open(caminho, newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        if tuple(leitor.fieldnames or ()) != COLUNAS:
            raise ValueError(f"{caminho}: esquema inesperado {leitor.fieldnames}, esperado {list(COLUNAS)}")
        q["esquema_ok"] = True
        for linha in leitor:
            q["linhas_brutas"] += 1
            try:
                x = Leitura(int(linha["ts_utc"]), float(linha["temp_c"]), float(linha["umid_pct"]), int(linha["ldr"]))
            except (TypeError, ValueError):
                q["invalidas"] += 1
                continue
            if any(math.isnan(v) or math.isinf(v) for v in (x.temp_c, x.umid_pct)):
                q["nao_numericas"] += 1
                continue
            if not all(FAIXAS[k][0] <= getattr(x, k) <= FAIXAS[k][1] for k in FAIXAS):
                q["fora_de_faixa"] += 1
                continue
            if ultimo_ts is not None and x.ts < ultimo_ts:
                q["fora_de_ordem"] += 1
            ultimo_ts = x.ts
            if x.ts in vistas:
                q["duplicadas"] += 1
                continue
            vistas[x.ts] = x
    leituras = sorted(vistas.values(), key=lambda l: l.ts)
    return leituras, resumir_leituras(leituras, q)


def resumir_leituras(leituras: List[Leitura], q: Optional[dict] = None) -> dict:
    """Buracos, saltos suspeitos, período e mín/máx/média. Serve para as leituras reais e para as simuladas."""
    q = dict(q or {"linhas_brutas": len(leituras), "esquema_ok": True, "invalidas": 0, "nao_numericas": 0,
                   "fora_de_faixa": 0, "duplicadas": 0, "fora_de_ordem": 0})
    q.update({"saltos_suspeitos_temp": 0, "buracos": 0, "maior_buraco_s": 0})
    for a, b in zip(leituras, leituras[1:]):
        dt = b.ts - a.ts
        if dt > BURACO_S:
            q["buracos"] += 1
            q["maior_buraco_s"] = max(q["maior_buraco_s"], dt)
        elif dt <= 180 and abs(b.temp_c - a.temp_c) > SALTO_TEMP:
            q["saltos_suspeitos_temp"] += 1
    q["linhas_limpas"] = len(leituras)
    if leituras:
        q["inicio_utc"] = datetime.fromtimestamp(leituras[0].ts, timezone.utc).isoformat()
        q["fim_utc"] = datetime.fromtimestamp(leituras[-1].ts, timezone.utc).isoformat()
        q["dias"] = round((leituras[-1].ts - leituras[0].ts) / 86400, 2)
        for k in ("temp_c", "umid_pct", "ldr"):
            v = [getattr(x, k) for x in leituras]
            q[f"{k}_min"], q[f"{k}_max"], q[f"{k}_media"] = min(v), max(v), round(sum(v) / len(v), 2)
    return q


def validar_atividades(caminho: Path, atividades_validas: Sequence[str]) -> Tuple[List[Tuple[int, str]], dict]:
    q = {"linhas_brutas": 0, "invalidas": 0, "desconhecidas": 0, "duplicadas": 0}
    if not caminho.exists():
        return [], dict(q, arquivo_ausente=True)
    vistos = set()
    with open(caminho, newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        if tuple(leitor.fieldnames or ()) != COLUNAS_ATIVIDADES:
            raise ValueError(f"{caminho}: esquema inesperado {leitor.fieldnames}")
        for linha in leitor:
            q["linhas_brutas"] += 1
            try:
                item = (int(linha["ts_utc"]), str(linha["atividade"]).strip())
            except (TypeError, ValueError):
                q["invalidas"] += 1
                continue
            if item[1] not in atividades_validas:
                q["desconhecidas"] += 1
                continue
            if item in vistos:
                q["duplicadas"] += 1
                continue
            vistos.add(item)
    q["linhas_limpas"] = len(vistos)
    return sorted(vistos), q


def validar_conversas(caminho: Path) -> Tuple[List[dict], dict]:
    """Frases confirmadas na conversa (memória). Só entram as coerentes (ficha com ponteiros válidos)."""
    from ia import gerador_corpus as gc
    q = {"linhas_brutas": 0, "invalidas": 0}
    if not caminho.exists():
        return [], dict(q, arquivo_ausente=True)
    boas = []
    for linha in caminho.read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        q["linhas_brutas"] += 1
        try:
            conv = json.loads(linha)
        except ValueError:
            conv = None
        if gc.conversa_valida(conv):
            boas.append({k: conv[k] for k in ("fala", "tipo", "ficha", "ts") if k in conv})
        else:
            q["invalidas"] += 1
    q["linhas_limpas"] = len(boas)
    return boas, q


# ======================================================================================
# PROCESSED -> CURATED
# ======================================================================================
def contar(exemplos, campo: str) -> Dict[str, int]:
    r: Dict[str, int] = {}
    for e in exemplos:
        v = getattr(e, campo)
        r[v] = r.get(v, 0) + 1
    return dict(sorted(r.items(), key=lambda kv: -kv[1]))


def manifesto(raw: Path, q_leit: dict, q_ativ: dict, corpus: dict, params: dict, cfg_sensores: dict) -> dict:
    arquivos = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(raw.glob("*.csv"))}
    partes = {p: {"exemplos": len(corpus[p]), "intencoes": contar(corpus[p], "intencao"),
                  "origens": contar(corpus[p], "origem")} for p in corpus}
    sinteticas = q_leit.get("origem") == "sinteticas"
    extra = {}
    if sinteticas:
        extra = {"fonte": "Leituras SIMULADAS (coleta/leituras_sinteticas.py: 1 por minuto, padrões plausíveis do "
                          "quarto) + texto da gramática escrita pelos autores. Sem dados pessoais.",
                 "permissao": "Dados simulados: podem ser publicados e refeitos por qualquer pessoa com a mesma semente."}
    return {**{
        "dataset": ("aura-sintetico-v" if sinteticas else "aura-quarto-v") + datetime.now(timezone.utc).strftime("%Y%m%d"),
        "fonte": "ESP32 + DHT11 (temperatura e umidade) + LDR (luz) -> Firebase Realtime Database (/leituras); "
                 "relatos de atividade pelo celular (/atividades). Texto das conversas: gramática escrita pelos autores.",
        "permissao": "Dados do próprio autor, coletados no próprio quarto, para uso acadêmico. Não publicados no Git "
                     "(ficam no DVC local), porque revelam a rotina de uma pessoa.",
        "gerado_em": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw": arquivos,
        "qualidade_leituras": q_leit, "qualidade_atividades": q_ativ,
        "alvo": "sequência de tokens: intenção, atividade e resposta (modelo de linguagem causal)",
        "split": {"estrategia": "cronológica: 70 % mais antigas = treino, 15 % = validação, 15 % mais recentes = teste; "
                                "exemplos de cobertura (horários sorteados) só no treino; vocabulário só do treino",
                  "partes": partes},
        "parametros": params,
        "sensor": {"incerteza": cfg_sensores.get("incerteza", "DHT11: ±2 °C, ±5 %"), "faixas_validas": {k: list(v) for k, v in FAIXAS.items()}},
        "cinco_vs": {
            "volume": f"{q_leit.get('linhas_limpas', 0)} leituras ({q_leit.get('dias', 0)} dias) e "
                      f"{sum(len(v) for v in corpus.values())} exemplos de conversa; cabe em memória (CPU).",
            "velocidade": "1 leitura a cada ~60 s (cerca de 1.440 por dia), em tempo real no Firebase; "
                          "o treino é em lote (batch), quando há dados novos.",
            "variedade": "séries numéricas (CSV), eventos de atividade (CSV), rotina (YAML), gramática de "
                         "conversa (YAML), JSON do Firebase e texto digitado pela pessoa.",
            "veracidade": "DHT11 erra ±2 °C e ±5 %; perto do ESP32 ele esquenta; há buracos de conexão e "
                          "relatos que podem estar errados (por isso a confirmação antes de gravar).",
            "valor": "responder sobre o ambiente do quarto e a rotina de estudo, com dicas e lembretes.",
        },
        "limitacoes_conhecidas": [
            "Poucos dias de dados: horários raros da semana aparecem pouco ou nada no teste.",
            "As respostas vêm de uma gramática; o modelo aprende a combiná-las, não conhecimento geral.",
            "Rótulos de atividade vêm da rotina cadastrada e dos relatos (avaliação parcialmente circular).",
        ],
    }, **extra}


def preparar(raw: Path = RAW, processed: Path = PROCESSED, curated: Path = CURATED, params: dict = None,
             config: str = "config.yaml", rotina_yaml: str = "rotina.yaml", log=print) -> dict:
    from ia import gerador_corpus as gc
    from ia.treinar import montar_corpus
    params = {**PARAMS_PADRAO, **(params or {})}
    cfg_sensores = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    rotina = ro.ler_rotina(rotina_yaml)
    atividades = gc.atividades_do_modelo(rotina)
    if params["leituras"] not in ORIGENS_LEITURAS:
        raise ValueError(f"preparar.leituras deve ser um de {ORIGENS_LEITURAS}, veio {params['leituras']!r}")
    if params["leituras"] == "sinteticas":       # sem os CSVs do ESP32: leituras simuladas (coleta/leituras_sinteticas.py)
        from coleta import leituras_sinteticas as ls
        leituras = ls.gerar(dias=params["dias_sinteticos"], semente=params["semente"])
        q_leit = dict(resumir_leituras(leituras), origem="sinteticas")
    else:
        leituras, q_leit = validar_leituras(raw / "leituras.csv")
        q_leit["origem"] = "raw"
    relatos, q_ativ = validar_atividades(raw / "atividades.csv", atividades)
    conversas, q_conv = validar_conversas(raw / "conversas.jsonl")
    processed.mkdir(parents=True, exist_ok=True)
    escrever_csv(str(processed / "leituras.csv"), leituras)
    escrever_csv_atividades(str(processed / "atividades.csv"), relatos)
    with open(processed / "conversas.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for conv in conversas:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")
    (processed / "qualidade.json").write_text(json.dumps({"leituras": q_leit, "atividades": q_ativ,
                                                          "conversas": q_conv}, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    log(f"PROCESSED: {q_leit['linhas_limpas']} de {q_leit['linhas_brutas']} leituras aproveitadas "
        f"(fora de faixa {q_leit['fora_de_faixa']}, duplicadas {q_leit['duplicadas']}, inválidas {q_leit['invalidas']}) "
        f"| {len(relatos)} relatos | {len(conversas)} conversas confirmadas")
    corpus, _, _ = montar_corpus(leituras, cfg_sensores, rotina, relatos, params["semente"], params["n_treino"],
                                 params["n_validacao"], params["n_teste"], params["n_cobertura"], conversas)
    curated.mkdir(parents=True, exist_ok=True)
    for parte, exemplos in corpus.items():
        gc.salvar_jsonl(exemplos, curated / f"{parte}.jsonl")
    m = manifesto(raw, q_leit, q_ativ, corpus, params, cfg_sensores)
    m["qualidade_conversas"] = q_conv
    (curated / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    log("CURATED: " + ", ".join(f"{p}={len(corpus[p])}" for p in corpus) + f" exemplos -> {curated}/ (+ manifest.json)")
    return m


def ler_params(caminho="params.yaml", secao="preparar") -> dict:
    p = Path(caminho)
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get(secao, {}) if p.exists() else {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RAW -> PROCESSED -> CURATED (validações + manifesto).")
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--processed", default=str(PROCESSED))
    ap.add_argument("--curated", default=str(CURATED))
    a = ap.parse_args(argv)
    try:
        preparar(Path(a.raw), Path(a.processed), Path(a.curated), ler_params())
    except (ValueError, OSError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
