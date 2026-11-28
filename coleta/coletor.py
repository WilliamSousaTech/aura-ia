"""Coletor de dataset: lê o ESP32 pela porta serial e grava um CSV.

Fluxo: você aperta o botão do ESP32 -> o PC mostra a leitura -> você digita a pergunta e a resposta
(Enter aceita a sugestão automática; "x" descarta) -> a linha vai para o CSV -> o OLED mostra "Salvo #N".

Uso (na pasta raiz do projeto):
    python -m coleta.coletor --listar
    python -m coleta.coletor --porta COM3
Feche o Monitor Serial da Arduino IDE antes: só um programa pode usar a porta.
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import yaml

from coleta.protocolo import Leitura, ProtocoloInvalido, parse_linha
from coleta.regras import categorias, sugerir_resposta

PERGUNTA_PADRAO = "Como está o ambiente?"
CSV_COLUNAS = [
    "id", "timestamp", "temp_c", "umid_pct", "ldr_raw", "pot_raw", "nivel", "ir_obstaculo",
    "temp_cat", "umid_cat", "luz_cat", "pergunta", "resposta", "fonte_resposta",
]


def carregar_config(caminho: str | Path) -> dict:
    with open(caminho, encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def proximo_id(caminho_csv: str | Path) -> int:
    caminho = Path(caminho_csv)
    if not caminho.exists():
        return 1
    with open(caminho, newline="", encoding="utf-8") as arquivo:
        return sum(1 for _ in csv.DictReader(arquivo)) + 1


def anexar_csv(caminho_csv: str | Path, registro: dict) -> None:
    caminho = Path(caminho_csv)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = not caminho.exists() or caminho.stat().st_size == 0
    with open(caminho, "a", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=CSV_COLUNAS)
        if novo:
            escritor.writeheader()
        escritor.writerow(registro)


def montar_registro(leitura: Leitura, id_: int, cfg: dict, pergunta: str, resposta: str,
                    fonte: str, timestamp: str) -> dict:
    temp_cat, umid_cat, luz_cat = categorias(leitura.temp_c, leitura.umid_pct, leitura.ldr_raw, cfg)
    return {
        "id": id_, "timestamp": timestamp,
        "temp_c": leitura.temp_c, "umid_pct": leitura.umid_pct,
        "ldr_raw": leitura.ldr_raw, "pot_raw": leitura.pot_raw, "nivel": leitura.nivel,
        "ir_obstaculo": leitura.ir_obstaculo,
        "temp_cat": temp_cat, "umid_cat": umid_cat, "luz_cat": luz_cat,
        "pergunta": pergunta, "resposta": resposta, "fonte_resposta": fonte,
    }
