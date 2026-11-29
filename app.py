"""Ponto de entrada para a Vercel: ela procura uma variável `app` neste arquivo.

O servidor de verdade está em servidor/app.py. Nada é lido ao importar: config.yaml, rotina.yaml,
o modelo (pasta modelo/) e as variáveis do Firebase são carregados na primeira chamada.
"""
from servidor.app import app  # noqa: F401
