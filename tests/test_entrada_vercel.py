"""app.py escolhe entre o servidor real e o modo demonstração pela variável AURA_MODO."""
import importlib
import sys


def _carregar(monkeypatch, modo):
    if modo is None:
        monkeypatch.delenv("AURA_MODO", raising=False)
    else:
        monkeypatch.setenv("AURA_MODO", modo)
    sys.modules.pop("app", None)
    return importlib.import_module("app")


def test_sem_variavel_usa_o_servidor_real(monkeypatch):
    from servidor import app as real
    assert _carregar(monkeypatch, None).app is real.app


def test_modo_demo_usa_o_banco_em_memoria(monkeypatch):
    from servidor import demo
    assert _carregar(monkeypatch, "demo").app is demo.app
    assert _carregar(monkeypatch, " DEMO ").app is demo.app
