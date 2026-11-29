"""Configuração comum dos testes: o MLflow fica desligado (os testes não devem criar mlflow.db no projeto)."""
import pytest


@pytest.fixture(autouse=True)
def _sem_mlflow(monkeypatch):
    monkeypatch.setenv("AURA_SEM_MLFLOW", "1")
