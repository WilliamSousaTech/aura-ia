"""Testes de servidor/firebase_rest.py. Sem rede e sem esperar: HTTP e relógio são falsos."""
import functools
import json
import urllib.parse
from datetime import datetime, timedelta

import pytest

from coleta import baixar_firebase as bf
from coleta import rotina as ro
from coleta.baixar_firebase import ErroFirebase, Leitura
from servidor import estado as es
from servidor import firebase_rest as fr
from servidor.firebase_rest import ClienteFirebase

API_KEY = "AIzaFAKE-CHAVE-DA-API"
EMAIL = "servidor@exemplo.com"
SENHA = "senha-super-secreta-123"
TOKEN = "TOKEN-SECRETO-ABC"
HOST = "meu-projeto-default-rtdb.firebaseio.com"
T0 = 1_795_500_000
VALIDAS = es.ATIVIDADES_PADRAO
SEGREDOS = (API_KEY, SENHA, TOKEN)


# ======================================================================================
# Dublês
# ======================================================================================
class Relogio:
    def __init__(self, t=float(T0)):
        self.t = t

    def __call__(self):
        return self.t


def login_ok(token=TOKEN):
    return 200, json.dumps({"idToken": token, "expiresIn": "3600"})


class Roteiro:
    """HTTP falso que devolve respostas na ordem em que foram combinadas e guarda cada chamada."""

    def __init__(self, *respostas):
        self.respostas = list(respostas)
        self.chamadas = []   # (metodo, url, corpo_json_ou_None)

    def __call__(self, metodo, url, corpo=None, cabecalhos=None):
        self.chamadas.append((metodo, url, json.loads(corpo) if corpo else None))
        if not self.respostas:
            raise AssertionError(f"chamada inesperada: {metodo} {url.split('?')[0]}")
        r = self.respostas.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def metodos(self):
        return [m for m, _, _ in self.chamadas]

    def consulta(self, i):
        return urllib.parse.parse_qs(urllib.parse.urlparse(self.chamadas[i][1]).query)


def cliente(http, relogio=None, **kw):
    return ClienteFirebase(API_KEY, EMAIL, SENHA, HOST, http=http, relogio=relogio or Relogio(), **kw)


def leitura_json(ts, temp=27.0, umid=50.0, ldr=100):
    return {"ts": ts, "temp_c": temp, "umid_pct": umid, "ldr": ldr}


def banco_leituras(*tss):
    return json.dumps({str(t): leitura_json(t) for t in tss})


class FakeBanco:
    """Banco falso COM estado: entende login, PUT, orderBy=$key, startAt e limitToLast como o RTDB."""

    def __init__(self):
        self.leituras, self.atividades = {}, {}
        self.logins = 0

    def __call__(self, metodo, url, corpo=None, cabecalhos=None):
        p = urllib.parse.urlparse(url)
        if "identitytoolkit" in p.netloc:
            self.logins += 1
            return login_ok()
        q = urllib.parse.parse_qs(p.query)
        assert q["auth"] == [TOKEN]
        pasta = p.path.removesuffix(".json").strip("/").split("/")
        if metodo == "PUT":
            assert pasta[0] == "atividades" and len(pasta) == 2
            self.atividades[pasta[1]] = json.loads(corpo)
            return 200, corpo.decode()
        base = {"leituras": self.leituras, "atividades": self.atividades}[pasta[0]]
        chaves = sorted(base)
        if "startAt" in q:
            inicio = json.loads(q["startAt"][0])
            chaves = [k for k in chaves if k >= inicio]
        if "limitToLast" in q:
            chaves = chaves[-int(q["limitToLast"][0]):]
        return 200, json.dumps({k: base[k] for k in chaves} or None)
