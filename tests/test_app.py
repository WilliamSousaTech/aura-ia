"""Testes de servidor/app.py. Sem rede e sem relógio de verdade: Firebase, relógio e arquivos são dublês."""
import base64
import json
import logging
import threading
import urllib.parse
from datetime import datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from coleta import baixar_firebase as bf
from coleta import rotina as ro
from coleta.baixar_firebase import ErroFirebase, Leitura
from coleta.rotina import carregar_rotina
from servidor import app as A
from servidor import estado as es
from servidor.firebase_rest import ClienteFirebase

SENHA = "senha-de-acesso-123"
API_KEY, EMAIL, SENHA_FB, TOKEN = "AIzaFAKE-CHAVE", "servidor@exemplo.com", "senha-firebase-secreta", "TOKEN-SECRETO-XYZ"
SEGREDOS = (SENHA, API_KEY, SENHA_FB, TOKEN)
CFG = {
    "temperatura_c": {"limites": [26, 31]},
    "umidade_pct": {"limites": [30, 60]},
    "luz": {"invertido": False, "limites": [1200, 2800]},
}
AGORA = datetime(2026, 11, 23, 15, 30, tzinfo=ro.FUSO_LOCAL)      # segunda-feira
TS = int(AGORA.timestamp())


def bloco(dias, ini, fim, atividade):
    return {"dias": dias, "inicio": ini, "fim": fim, "atividade": atividade}


ROTINA = carregar_rotina({"aviso_validade_h": 4, "blocos": [bloco("seg-sex", "14:00", "18:00", "faculdade"),
                                                           bloco("seg-sex", "20:00", "22:00", "academia")]})


def basic(senha=SENHA, usuario="qualquer"):
    return {"Authorization": "Basic " + base64.b64encode(f"{usuario}:{senha}".encode()).decode()}


AUTH = basic()


# ======================================================================================
# Dublês
# ======================================================================================
class Banco:
    """Firebase falso COM estado (leituras e atividades) que guarda as chamadas e pode falhar sob comando."""

    def __init__(self):
        self.leituras, self.atividades, self.chamadas, self.logins = {}, {}, [], 0
        self.falha = None            # exceção a levantar, ou "http500"
        self.falha_so_em = None      # "leituras" | "atividades": limita a falha a essa pasta

    def __call__(self, metodo, url, corpo=None, cabecalhos=None):
        p = urllib.parse.urlparse(url)
        if "identitytoolkit" in p.netloc:
            self.logins += 1
            return 200, json.dumps({"idToken": TOKEN, "expiresIn": "3600"})
        q = urllib.parse.parse_qs(p.query)
        pasta = p.path.removesuffix(".json").strip("/").split("/")
        self.chamadas.append((metodo, pasta, {k: v[0] for k, v in q.items() if k != "auth"}))
        if self.falha is not None and self.falha_so_em in (None, pasta[0]):
            if self.falha == "http500":
                return 500, "{}"
            raise self.falha
        if metodo == "PUT":
            self.atividades[pasta[1]] = json.loads(corpo)
            return 200, corpo.decode()
        base = {"leituras": self.leituras, "atividades": self.atividades}[pasta[0]]
        chaves = sorted(base)
        if "startAt" in q:
            chaves = [k for k in chaves if k >= json.loads(q["startAt"][0])]
        if "limitToLast" in q:
            chaves = chaves[-int(q["limitToLast"][0]):]
        return 200, json.dumps({k: base[k] for k in chaves} or None)

    def poe_leitura(self, atras=20, temp=27.4, umid=52.0, ldr=2000):
        self.leituras[str(TS - atras)] = {"ts": TS - atras, "temp_c": temp, "umid_pct": umid, "ldr": ldr}

    def poe_aviso(self, atras_s, atividade):
        self.atividades[str(TS - atras_s)] = {"atividade": atividade}
