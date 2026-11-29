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


def montar(banco=None, **kw):
    """(cliente de teste, banco) com tudo injetado. `kw` sobrescreve qualquer argumento de criar_app."""
    banco = banco if banco is not None else Banco()
    args = dict(senha=SENHA, cfg=CFG, rotina=ROTINA, relogio=lambda: AGORA,
                firebase=ClienteFirebase(API_KEY, EMAIL, SENHA_FB, "meu-projeto-default-rtdb.firebaseio.com", http=banco,
                                         relogio=lambda: float(TS)))
    args.update(kw)
    return TestClient(A.criar_app(**args), raise_server_exceptions=False), banco


def corpo_json(resp):
    assert resp.headers["content-type"].startswith("application/json")
    return resp.json()


ROTAS_PROTEGIDAS = [("GET", "/"), ("GET", "/estado"), ("POST", "/perguntar"), ("POST", "/atividade")]


# ======================================================================================
# Senha
# ======================================================================================
def test_saude_e_publica_e_nao_toca_no_firebase():
    c, banco = montar(senha=None, env={})              # nem senha configurada atrapalha
    r = c.get("/saude")
    assert r.status_code == 200 and corpo_json(r) == {"ok": True}
    assert banco.chamadas == [] and banco.logins == 0


@pytest.mark.parametrize("metodo,rota", ROTAS_PROTEGIDAS)
def test_sem_senha_no_pedido_e_401_com_desafio(metodo, rota):
    c, banco = montar()
    r = c.request(metodo, rota)
    assert r.status_code == 401 and corpo_json(r) == {"detalhe": A.M_NAO_AUTORIZADO}
    assert r.headers["www-authenticate"] == f'Basic realm="{A.REALM}", charset="UTF-8"'
    assert banco.chamadas == [] and banco.logins == 0


@pytest.mark.parametrize("metodo,rota", ROTAS_PROTEGIDAS)
def test_senha_errada_e_401(metodo, rota):
    c, banco = montar()
    for errada in ("outra-senha-123", SENHA + "x", SENHA[:-1], SENHA.upper(), "", " " + SENHA):
        assert c.request(metodo, rota, headers=basic(errada)).status_code == 401, errada
    assert banco.chamadas == []


@pytest.mark.parametrize("metodo,rota", ROTAS_PROTEGIDAS)
def test_senha_certa_passa(metodo, rota):
    c, _ = montar()
    assert c.request(metodo, rota, headers=AUTH, content=b'{"texto": "calor", "atividade": "estudo"}').status_code != 401


@pytest.mark.parametrize("usuario", ["", "x", "admin", "Maria José"])    # o usuário não pode ter ":" (RFC 7617)
def test_o_usuario_digitado_e_ignorado(usuario):
    c, _ = montar()
    assert c.get("/estado", headers=basic(SENHA, usuario)).status_code == 200


def test_senha_com_dois_pontos_e_acentos():
    senha = "çenha:com:dois-pontos-é"
    c, _ = montar(senha=senha)
    assert c.get("/estado", headers=basic(senha)).status_code == 200
    assert c.get("/estado", headers=basic("çenha")).status_code == 401


@pytest.mark.parametrize("cabecalho", [
    "Basic", "Basic ", "Basic !!!nao-e-base64!!!", "Bearer " + base64.b64encode(f"x:{SENHA}".encode()).decode(),
    "Basic " + base64.b64encode(SENHA.encode()).decode(),                    # sem ':'
    "Basic " + base64.b64encode(b"x:\xff\xfe\xfd").decode(),                 # UTF-8 inválido
    "Token abc", "", "basic=abc", "Basic " + base64.b64encode(f"x:{SENHA}".encode()).decode()[:-3],
    "Basic " + base64.b64encode(f"x:{SENHA}".encode()).decode()[:6] + "*!" + base64.b64encode(f"x:{SENHA}".encode()).decode()[6:],
])
def test_cabecalho_malformado_e_401(cabecalho):
    c, _ = montar()
    assert c.get("/estado", headers={"Authorization": cabecalho}).status_code == 401


@pytest.mark.parametrize("esquema", ["Basic", "basic", "BASIC"])
def test_esquema_basic_nao_diferencia_maiusculas(esquema):
    c, _ = montar()
    valor = base64.b64encode(f"x:{SENHA}".encode()).decode()
    assert c.get("/estado", headers={"Authorization": f"{esquema} {valor}"}).status_code == 200


@pytest.mark.parametrize("env", [{}, {A.VARIAVEL_SENHA: ""}, {A.VARIAVEL_SENHA: "   "}, {A.VARIAVEL_SENHA: "\r\n"}])
def test_sem_senha_configurada_recusa_tudo_mesmo_com_cabecalho(env):
    c, banco = montar(senha=None, env=env)
    for metodo, rota in ROTAS_PROTEGIDAS:
        r = c.request(metodo, rota, headers=basic("qualquer-coisa-123"))
        assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_SEM_SENHA}
    assert banco.chamadas == []


@pytest.mark.parametrize("tamanho,aceita", [(7, False), (8, True), (30, True)])
def test_senha_curta_nao_e_aceita(tamanho, aceita):
    senha = "a" * tamanho
    c, _ = montar(senha=None, env={A.VARIAVEL_SENHA: senha})
    r = c.get("/estado", headers=basic(senha))
    assert (r.status_code == 200) is aceita
    if not aceita:
        assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_SENHA_CURTA}


def test_senha_vem_da_variavel_de_ambiente_sem_a_quebra_de_linha():
    c, _ = montar(senha=None, env={A.VARIAVEL_SENHA: SENHA + "\r\n"})
    assert c.get("/estado", headers=AUTH).status_code == 200


def test_senha_e_lida_a_cada_pedido():
    env = {}
    c, _ = montar(senha=None, env=env)
    assert c.get("/estado", headers=AUTH).status_code == 503
    env[A.VARIAVEL_SENHA] = SENHA
    assert c.get("/estado", headers=AUTH).status_code == 200


def test_senha_nunca_aparece_na_resposta_de_erro():
    c, _ = montar()
    r = c.get("/estado", headers=basic("tentativa-secreta-777"))
    assert "tentativa-secreta-777" not in r.text and SENHA not in r.text and "tentativa" not in str(r.headers)


# ---- funções da senha, sem HTTP ------------------------------------------------------
@pytest.mark.parametrize("bruta,esperada", [("abcdefgh", "abcdefgh"), ("abcdefgh\n", "abcdefgh"), ("abcdefgh\r\n", "abcdefgh"),
                                            (" abcdefg ", " abcdefg "), ("é" * 8, "é" * 8)])
def test_validar_senha_configurada_aceita(bruta, esperada):
    assert A.validar_senha_configurada(bruta) == esperada


@pytest.mark.parametrize("bruta,msg", [(None, A.M_SEM_SENHA), (5, A.M_SEM_SENHA), ("", A.M_SEM_SENHA), ("   ", A.M_SEM_SENHA),
                                       ("\r\n", A.M_SEM_SENHA), ("1234567", A.M_SENHA_CURTA), ("1234567\n", A.M_SENHA_CURTA)])
def test_validar_senha_configurada_recusa(bruta, msg):
    with pytest.raises(A._Falha) as e:
        A.validar_senha_configurada(bruta)
    assert e.value.status == 503 and e.value.detalhe == msg


@pytest.mark.parametrize("cabecalho,esperada", [
    ("Basic " + base64.b64encode(b"u:senha").decode(), "senha"),
    ("Basic " + base64.b64encode(b":senha").decode(), "senha"),
    ("Basic " + base64.b64encode(b"u:").decode(), ""),
    ("Basic " + base64.b64encode(b"u:a:b").decode(), "a:b"),
    ("  Basic   " + base64.b64encode(b"u:senha").decode() + "  ", "senha"),
    ("Basic " + base64.b64encode("u:çé".encode()).decode(), "çé"),
])
def test_senha_do_cabecalho(cabecalho, esperada):
    assert A.senha_do_cabecalho(cabecalho) == esperada


@pytest.mark.parametrize("ruim", [None, 5, "", "Basic", "Basic %%%", "Bearer abc", "Basic " + base64.b64encode(b"sem-dois-pontos").decode()])
def test_senha_do_cabecalho_invalido(ruim):
    assert A.senha_do_cabecalho(ruim) is None


def test_senha_confere():
    assert A.senha_confere("abc12345", "abc12345")
    assert not A.senha_confere("abc12346", "abc12345") and not A.senha_confere("abc1234", "abc12345")
    assert not A.senha_confere("", "abc12345") and not A.senha_confere(None, "abc12345")
    assert not A.senha_confere("abc12345" + "x" * 1000, "abc12345")
