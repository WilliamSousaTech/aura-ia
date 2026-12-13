"""Ponto de entrada para a Vercel: ela procura uma variável `app` neste arquivo.

O servidor de verdade está em servidor/app.py. Nada é lido ao importar: config.yaml, rotina.yaml,
o modelo (pasta modelo/) e as variáveis do Firebase são carregados na primeira chamada.

Com AURA_MODO=demo, sobe o modo demonstração público (servidor/demo.py): o mesmo app e o mesmo modelo,
com o Firebase trocado por um banco em memória. Serve para publicar um demo sem expor dados pessoais.
"""
import os

# A Vercel procura um `app` no TOPO do arquivo (fora de if/else); sem isso o build falha com
# FASTAPI_ENTRYPOINT_NOT_FOUND. O modo demonstração só troca o objeto depois.
from servidor.app import app  # noqa: F401

if os.environ.get("AURA_MODO", "").strip().lower() == "demo":
    from servidor.demo import app  # noqa: F401,F811
