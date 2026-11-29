"""Registro dos experimentos no MLflow (opcional: sem o pacote instalado, nada é registrado e o treino segue igual).

Onde fica:
  - parâmetros, métricas e tags: banco SQLite `mlflow.db` na raiz do projeto;
  - artefatos (relatório, curvas, configuração): pasta `mlruns/`.
Ver no navegador:  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

O MLflow só OBSERVA o treino: nada aqui muda pesos, dados ou a escolha do modelo.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, Optional

EXPERIMENTO = "aura-transformer"
URI_PADRAO = "sqlite:///mlflow.db"
VARIAVEL_DESLIGAR = "AURA_SEM_MLFLOW"      # =1 desliga o registro (usado nos testes automáticos)


def _numericos(d: Dict) -> Dict[str, float]:
    return {k: float(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


class Rastreio:
    """Uma run do MLflow. Use como `with Rastreio("nome", params) as r: r.metricas({...}, passo)`."""

    def __init__(self, nome: str, params: Optional[Dict] = None, uri: Optional[str] = None,
                 experimento: str = EXPERIMENTO, ligado: Optional[bool] = None):
        self.nome, self.params, self.uri, self.experimento = nome, dict(params or {}), uri, experimento
        self._mlflow = None
        self.run_id: Optional[str] = None
        if ligado is None:
            ligado = os.environ.get(VARIAVEL_DESLIGAR, "") != "1"
        if ligado:
            try:
                os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
                import mlflow  # noqa: F401 (import tardio: o servidor e os testes não precisam dele)
                self._mlflow = mlflow
            except ImportError:
                self._mlflow = None

    @property
    def ativo(self) -> bool:
        return self._mlflow is not None

    def __enter__(self) -> "Rastreio":
        if self.ativo:
            m = self._mlflow
            m.set_tracking_uri(self.uri or os.environ.get("MLFLOW_TRACKING_URI", URI_PADRAO))
            m.set_experiment(self.experimento)
            self.run_id = m.start_run(run_name=self.nome).info.run_id
            m.log_params({k: str(v)[:250] for k, v in self.params.items()})
        return self

    def __exit__(self, tipo, valor, tb) -> None:
        if self.ativo:
            self._mlflow.end_run(status="FAILED" if tipo else "FINISHED")

    def metricas(self, valores: Dict, passo: Optional[int] = None) -> None:
        if self.ativo:
            self._mlflow.log_metrics(_numericos(valores), step=passo)

    def tags(self, valores: Dict) -> None:
        if self.ativo:
            self._mlflow.set_tags({k: str(v) for k, v in valores.items()})

    def artefatos(self, caminhos: Iterable) -> None:
        if self.ativo:
            for c in caminhos:
                if Path(c).is_file():
                    self._mlflow.log_artifact(str(c))
