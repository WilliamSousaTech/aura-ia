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


# ======================================================================================
# Configuração e segredos
# ======================================================================================
def test_de_ambiente_le_as_tres_variaveis():
    env = {"FIREBASE_API_KEY": API_KEY, "FIREBASE_EMAIL": EMAIL, "FIREBASE_SENHA": SENHA}
    http = Roteiro(login_ok(), (200, "null"))
    ClienteFirebase.de_ambiente(env, http=http).ultima_leitura()
    assert http.chamadas[1][1].startswith(f"https://{bf.HOST_PADRAO}/leituras.json?")   # sem FIREBASE_HOST: padrão


def test_de_ambiente_usa_host_informado():
    env = {"FIREBASE_API_KEY": API_KEY, "FIREBASE_EMAIL": EMAIL, "FIREBASE_SENHA": SENHA, "FIREBASE_HOST": "https://outro.firebasedatabase.app/"}
    http = Roteiro(login_ok(), (200, "null"))
    ClienteFirebase.de_ambiente(env, http=http).ultima_leitura()
    assert http.chamadas[1][1].startswith("https://outro.firebasedatabase.app/leituras.json?")


def test_de_ambiente_faltando_lista_so_os_nomes():
    env = {"FIREBASE_API_KEY": API_KEY, "FIREBASE_EMAIL": "", "FIREBASE_SENHA": "   "}
    with pytest.raises(ValueError) as e:
        ClienteFirebase.de_ambiente(env)
    msg = str(e.value)
    assert "FIREBASE_EMAIL" in msg and "FIREBASE_SENHA" in msg and "FIREBASE_API_KEY" not in msg
    assert API_KEY not in msg


def test_de_ambiente_sem_nada():
    with pytest.raises(ValueError, match="FIREBASE_API_KEY, FIREBASE_EMAIL, FIREBASE_SENHA"):
        ClienteFirebase.de_ambiente({})


def test_de_ambiente_tira_espacos_e_quebra_de_linha_colados():
    env = {"FIREBASE_API_KEY": f"  {API_KEY}\n", "FIREBASE_EMAIL": f"{EMAIL}\r\n", "FIREBASE_SENHA": SENHA + "\r\n"}
    http = Roteiro(login_ok(), (200, "null"))
    ClienteFirebase.de_ambiente(env, http=http).ultima_leitura()
    metodo, url, corpo = http.chamadas[0]
    assert urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["key"] == [API_KEY]
    assert corpo["email"] == EMAIL and corpo["password"] == SENHA


@pytest.mark.parametrize("campo", ["api_key", "email", "senha", "host"])
@pytest.mark.parametrize("vazio", ["", "   ", None, 5])
def test_construtor_recusa_campo_vazio(campo, vazio):
    args = {"api_key": API_KEY, "email": EMAIL, "senha": SENHA, "host": HOST}
    args[campo] = vazio
    with pytest.raises(ValueError, match=campo):
        ClienteFirebase(**args)


def test_repr_nao_mostra_segredos():
    c = cliente(Roteiro(login_ok(), (200, "null")))
    c.ultima_leitura()   # agora o token existe
    texto = repr(c) + str(c)
    assert HOST in texto
    for segredo in (*SEGREDOS, EMAIL):
        assert segredo not in texto


def test_host_com_https_e_barra_e_normalizado():
    http = Roteiro(login_ok(), (200, "null"))
    ClienteFirebase(API_KEY, EMAIL, SENHA, f"https://{HOST}/", http=http).ultima_leitura()
    assert http.chamadas[1][1].startswith(f"https://{HOST}/leituras.json?")


def test_http_padrao_tem_timeout_curto():
    c = ClienteFirebase(API_KEY, EMAIL, SENHA, HOST)
    assert isinstance(c._http, functools.partial)
    assert c._http.func is bf._http_urllib and c._http.keywords == {"timeout": fr.TIMEOUT_S}
    assert fr.TIMEOUT_S <= 8


# ======================================================================================
# Token: cache, renovação e 401
# ======================================================================================
def test_login_uma_vez_e_token_reaproveitado():
    http = Roteiro(login_ok(), (200, "null"), (200, "null"), (200, "null"))
    c = cliente(http)
    c.ultima_leitura(); c.ultima_leitura(); c.avisos_recentes(T0)
    assert http.metodos() == ["POST", "GET", "GET", "GET"]
    assert all(http.consulta(i)["auth"] == [TOKEN] for i in (1, 2, 3))


def test_renova_depois_de_50_minutos():
    rel = Relogio()
    http = Roteiro(login_ok("T1"), (200, "null"), login_ok("T2"), (200, "null"))
    c = cliente(http, rel)
    c.ultima_leitura()
    rel.t += fr.VALIDADE_TOKEN_S
    c.ultima_leitura()
    assert http.metodos() == ["POST", "GET", "POST", "GET"]
    assert http.consulta(1)["auth"] == ["T1"] and http.consulta(3)["auth"] == ["T2"]


def test_um_segundo_antes_do_limite_nao_renova():
    rel = Relogio()
    http = Roteiro(login_ok(), (200, "null"), (200, "null"))
    c = cliente(http, rel)
    c.ultima_leitura()
    rel.t += fr.VALIDADE_TOKEN_S - 1
    c.ultima_leitura()
    assert http.metodos() == ["POST", "GET", "GET"]
