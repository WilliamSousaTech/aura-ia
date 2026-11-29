"""Exporta as runs do MLflow para reports/ (o banco mlflow.db fica fora do Git; o export é a evidência verificável).

Uso:  python -m ia.exportar_mlflow        -> reports/mlflow_runs.csv e reports/mlflow_runs.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from ia.rastreio import EXPERIMENTO, URI_PADRAO


def exportar(uri: str = URI_PADRAO, pasta: Path = Path("reports"), experimento: str = EXPERIMENTO) -> int:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    cliente = mlflow.tracking.MlflowClient(uri)
    exp = cliente.get_experiment_by_name(experimento)
    if exp is None:
        raise ValueError(f"experimento {experimento!r} não encontrado em {uri}: rode antes  dvc repro")
    runs = cliente.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"])
    linhas = []
    for r in runs:
        curva = [{"passo": m.step, "valor": m.value} for m in cliente.get_metric_history(r.info.run_id, "perda_validacao")]
        linhas.append({
            "run_id": r.info.run_id, "nome": r.info.run_name, "status": r.info.status,
            "inicio_utc": datetime.fromtimestamp(r.info.start_time / 1000, timezone.utc).isoformat(timespec="seconds"),
            "parametros": dict(r.data.params), "metricas": {k: round(v, 6) for k, v in r.data.metrics.items()},
            "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
            "curva_validacao": curva,
            "artefatos": [a.path for a in cliente.list_artifacts(r.info.run_id)],
        })
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "mlflow_runs.json").write_text(json.dumps({"experimento": experimento, "runs": linhas},
                                                       ensure_ascii=False, indent=1), encoding="utf-8")
    colunas = ["nome", "run_id", "status", "inicio_utc", "lr", "passos", "dataset", "melhor_perda_validacao",
               "perda_teste", "intencao_geracao", "ficha_exata", "artefatos"]
    with open(pasta / "mlflow_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(colunas)
        for x in linhas:
            p, m = x["parametros"], x["metricas"]
            w.writerow([x["nome"], x["run_id"], x["status"], x["inicio_utc"], p.get("lr", ""), p.get("passos", ""),
                        p.get("dataset", ""), m.get("melhor_perda_validacao", ""), m.get("perda_teste", ""),
                        m.get("intencao_geracao", ""), m.get("ficha_exata", ""), " ".join(x["artefatos"])])
    return len(linhas)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Exporta as runs do MLflow para reports/.")
    ap.add_argument("--uri", default=os.environ.get("MLFLOW_TRACKING_URI", URI_PADRAO))
    ap.add_argument("--pasta", default="reports")
    a = ap.parse_args(argv)
    try:
        n = exportar(a.uri, Path(a.pasta))
    except (ValueError, ImportError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    print(f"{n} runs exportadas para {a.pasta}/mlflow_runs.csv e mlflow_runs.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
