"""Experimentos comparáveis + escolha pela validação + teste reservado aberto UMA vez.

Uso:  python -m ia.experimentos           (lê data/curated/ e a seção `treino` de params.yaml)

1. Lê a camada CURATED (feita por `python -m coleta.preparar`).
2. Treina cada experimento de params.yaml com os MESMOS dados e a MESMA semente (só muda o que a hipótese testa),
   registrando parâmetros e a curva de cada um no MLflow.
3. Escolhe o de menor perda de VALIDAÇÃO.
4. Só então abre o TESTE, para o escolhido, e salva modelo/ + reports/ (curvas, tabela, métricas, erros).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

import torch
import yaml

from coleta import rotina as ro
from ia import gerador_corpus as gc
from ia import relatorios as rel
from ia import treinar as tr
from ia.rastreio import Rastreio

# v1.1 (13/12/2026): hipótese registrada ANTES do treino. Em 28/11 venceu 3e-3 e em 01/12 venceu 1e-2, por menos de 2 %.
HIPOTESE = ("Com a gramática maior e 3000 passos, 1e-2 e 3e-3 ficam próximas (diferença menor que 3 % na perda de "
            "validação) e 1e-3 continua atrás, porque aprende devagar no mesmo número de passos.")
PADRAO = {"passos": 2000, "lote": 64, "semente": 42, "n_embd": 64, "n_layer": 3, "n_head": 4, "dropout": 0.1,
          "experimentos": [{"nome": "lr_1e-2", "lr": 0.01}, {"nome": "lr_3e-3", "lr": 0.003},
                           {"nome": "lr_1e-3", "lr": 0.001}]}


def ler_curated(pasta: Path):
    corpus = {p: gc.ler_jsonl(pasta / f"{p}.jsonl") for p in gc.PARTES}
    manifest = json.loads((pasta / "manifest.json").read_text(encoding="utf-8"))
    return corpus, manifest


def rodar(curated: Path, saida_modelo: Path, reports: Path, params: dict, log=print, mlflow_uri=None) -> dict:
    params = {**PADRAO, **(params or {})}
    rotina = ro.ler_rotina("rotina.yaml")
    atividades = gc.atividades_do_modelo(rotina)
    g = gc.carregar_gramatica(atividades)
    corpus, manifest = ler_curated(curated)
    q = manifest.get("qualidade_leituras", {})
    comuns = {k: params[k] for k in ("passos", "lote", "semente", "n_embd", "n_layer", "n_head", "dropout")}
    runs: List[dict] = []
    for exp in params["experimentos"]:
        cfg = {**comuns, **{k: v for k, v in exp.items() if k != "nome"}}
        log(f"\n=== experimento {exp['nome']}: {cfg}")
        info = {"nome": exp["nome"], "params": cfg, "dataset": manifest.get("dataset"),
                "dados_sha256": next(iter(manifest.get("raw", {}).values()), {}).get("sha256", "")[:16]}
        with Rastreio(exp["nome"], {**cfg, "dataset": info["dataset"], "dados_sha256": info["dados_sha256"],
                                    "exemplos_treino": len(corpus["treino"])}, uri=mlflow_uri) as r:
            modelo, vocab, dados, hist = tr.treinar_run(
                corpus, atividades, cfg["passos"], cfg["lote"], cfg["lr"], cfg["semente"], cfg["n_embd"],
                cfg["n_layer"], cfg["n_head"], cfg["dropout"], log, lambda reg: r.metricas(reg, reg["passo"]))
            melhor = min(h["perda_validacao"] for h in hist)
            r.metricas({"melhor_perda_validacao": melhor})
            runs.append({**info, "historico": hist, "melhor_val": melhor, "run_id": r.run_id,
                         "estado": {k: v.clone() for k, v in modelo.state_dict().items()}, "vocab": vocab,
                         "dados": dados, "cfg_modelo": modelo.cfg})
    escolhido = min(runs, key=lambda x: x["melhor_val"])
    escolhido["escolhido"] = True
    log(f"\nescolhido pela VALIDAÇÃO: {escolhido['nome']} (perda {escolhido['melhor_val']:.4f}); abrindo o teste...")
    modelo = tr.mdl.TransformerPequeno(escolhido["cfg_modelo"])
    modelo.load_state_dict(escolhido["estado"])
    modelo.eval()
    relatorio = tr.avaliar_no_teste(modelo, escolhido["vocab"], escolhido["dados"], corpus, g, rotina,
                                    escolhido["historico"], params["semente"], n_leituras=q.get("linhas_limpas", 0),
                                    dias=q.get("dias", 0.0), n_relatos=manifest.get("qualidade_atividades", {})
                                    .get("linhas_limpas", 0))
    relatorio["experimento"] = {"nome": escolhido["nome"], "params": escolhido["params"], "run_id": escolhido["run_id"],
                                "dataset": manifest.get("dataset"),
                                "comparados": [{"nome": x["nome"], "melhor_perda_validacao": x["melhor_val"],
                                                "run_id": x["run_id"]} for x in runs]}
    tr.salvar_modelo(saida_modelo, modelo, escolhido["vocab"], atividades, relatorio)
    reports.mkdir(parents=True, exist_ok=True)
    rel.curvas(runs, reports / "curvas.png")
    rel.tabela_experimentos(runs, {**escolhido, "relatorio": relatorio}, HIPOTESE, reports / "experimentos.md")
    rel.erros(relatorio, reports / "erros.md")
    rel.metricas(relatorio, {"experimento_escolhido": escolhido["nome"]}, reports / "metricas.json")
    with Rastreio(escolhido["nome"] + "-teste", {"escolhido": escolhido["nome"], "run_treino": escolhido["run_id"]},
                  uri=mlflow_uri) as r:
        r.metricas({k: v for k, v in json.loads((reports / "metricas.json").read_text(encoding="utf-8")).items()})
        r.tags({"fase": "teste_reservado", "escolhido": escolhido["nome"]})
        r.artefatos([reports / "curvas.png", reports / "experimentos.md", reports / "erros.md",
                     reports / "metricas.json", saida_modelo / "config.json", curated / "manifest.json"])
    return relatorio


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Experimentos comparáveis (MLflow) + teste reservado.")
    ap.add_argument("--curated", default="data/curated")
    ap.add_argument("--saida", default=tr.PASTA_PADRAO)
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    p = Path("params.yaml")
    params = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("treino", {}) if p.exists() else {}
    try:
        relatorio = rodar(Path(a.curated), Path(a.saida), Path(a.reports), params)
    except (ValueError, OSError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    tr.imprimir_relatorio(relatorio)
    print(f"\nModelo escolhido salvo em {a.saida}/ | evidências em {a.reports}/ | MLflow: "
          "mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
