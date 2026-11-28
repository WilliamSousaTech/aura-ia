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


def rodar(ser, caminho_csv: str | Path, cfg: dict, entrada: Callable[[str], str] = input,
          saida: Callable[..., None] = print, agora: Callable[[], datetime] = datetime.now) -> int:
    """Loop principal. `ser` precisa de readline(), write(bytes) e reset_input_buffer().
    Termina com Ctrl+C e devolve quantas amostras foram salvas."""
    rng = random.Random(cfg.get("semente_sugestoes", 42))
    salvas = 0
    try:
        while True:
            bruto = ser.readline()
            if not bruto:
                continue
            linha = bruto.decode("utf-8", errors="replace").strip()
            try:
                leitura = parse_linha(linha)
            except ProtocoloInvalido as erro:
                saida(f"[aviso] linha ignorada: {erro}")
                continue
            if leitura is None:
                if linha.startswith("#"):
                    saida(linha)
                continue
            if leitura.tipo == "D":
                saida(_status(leitura), end="\r", flush=True)
                continue
            # tipo "B": botão apertado
            if not leitura.dht_ok:
                saida("\nDHT11 sem leitura válida (nan). Espere 2 segundos e aperte de novo.")
                ser.write(b"NAK,dht\n")
                continue
            temp_cat, umid_cat, luz_cat = categorias(leitura.temp_c, leitura.umid_pct, leitura.ldr_raw, cfg)
            sugestao = sugerir_resposta(temp_cat, umid_cat, luz_cat, leitura.nivel, rng)
            saida(f"\n{_status(leitura)}\nCategorias: temp={temp_cat} umid={umid_cat} luz={luz_cat}")
            pergunta = entrada(f"Pergunta [Enter = '{PERGUNTA_PADRAO}']: ").strip() or PERGUNTA_PADRAO
            resposta = entrada(f"Resposta [Enter = sugestão | x = descartar]\n  sugestão: {sugestao}\n> ").strip()
            if resposta.lower() == "x":
                ser.write(b"NAK,descartado\n")
                saida("Descartada.")
            else:
                fonte = "manual" if resposta else "sugestao"
                id_ = proximo_id(caminho_csv)
                registro = montar_registro(leitura, id_, cfg, pergunta, resposta or sugestao, fonte,
                                           agora().isoformat(timespec="seconds"))
                anexar_csv(caminho_csv, registro)
                ser.write(f"ACK,{id_}\n".encode("utf-8"))
                salvas += 1
                saida(f"Salva #{id_} em {caminho_csv}")
            ser.reset_input_buffer()  # descarta a telemetria que acumulou enquanto você digitava
    except KeyboardInterrupt:
        saida(f"\nEncerrado. {salvas} amostra(s) salva(s) nesta sessão.")
    return salvas


def _status(l: Leitura) -> str:
    temp = "nan" if l.temp_c is None else f"{l.temp_c:.1f}C"
    umid = "nan" if l.umid_pct is None else f"{l.umid_pct:.0f}%"
    return f"T={temp} U={umid} LDR={l.ldr_raw} POT={l.pot_raw} nivel={l.nivel} IR={'OBST' if l.ir_obstaculo else 'livre'}  "


def main() -> None:
    ap = argparse.ArgumentParser(description="Coletor de dataset do ESP32")
    ap.add_argument("--porta", help="ex.: COM3 (Windows) ou /dev/ttyUSB0 (Linux)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--saida", default="data/raw/dataset_sensores.csv")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--listar", action="store_true", help="lista as portas seriais e sai")
    args = ap.parse_args()

    import serial  # importado aqui para os testes não exigirem pyserial
    from serial.tools import list_ports

    if args.listar:
        for p in list_ports.comports():
            print(f"{p.device}  {p.description}")
        return
    if not args.porta:
        ap.error("informe --porta (use --listar para ver as portas)")
    cfg = carregar_config(args.config)
    with serial.Serial(args.porta, args.baud, timeout=1) as ser:
        time.sleep(2)  # abrir a porta reinicia o ESP32; espera ele voltar
        ser.reset_input_buffer()
        print(f"Conectado em {args.porta}. Aperte o botão do ESP32 para salvar uma amostra. Ctrl+C encerra.")
        rodar(ser, args.saida, cfg)


if __name__ == "__main__":
    main()
