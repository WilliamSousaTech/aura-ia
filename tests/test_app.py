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
        self.memoria, self.conversas = {}, {}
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
        if metodo == "POST":
            destino = self.memoria.setdefault(pasta[1], {}) if pasta[0] == "memoria" else self.conversas
            chave = f"-N{len(destino):04d}"
            destino[chave] = json.loads(corpo)
            return 200, json.dumps({"name": chave})
        if pasta[0] == "memoria":
            return 200, json.dumps(self.memoria or None)
        base = {"leituras": self.leituras, "atividades": self.atividades, "conversas": self.conversas}[pasta[0]]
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


# ======================================================================================
# Página, cabeçalhos e rotas desconhecidas
# ======================================================================================
def test_pagina_e_o_arquivo_com_cabecalhos_de_seguranca():
    c, banco = montar()
    r = c.get("/", headers=AUTH)
    assert r.status_code == 200 and r.content == (A.PASTA_WEB / "index.html").read_bytes()
    assert r.headers["content-type"] == "text/html; charset=utf-8"
    assert r.headers["cache-control"] == "no-store" and r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    csp = r.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "connect-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "http" not in csp and "*" not in csp
    assert banco.chamadas == []


def test_pagina_ausente_e_503(tmp_path):
    c, _ = montar(pasta_web=tmp_path)
    r = c.get("/", headers=AUTH)
    assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_PAGINA} and str(tmp_path) not in r.text


def test_pagina_usa_a_pasta_informada(tmp_path):
    (tmp_path / "index.html").write_text("<p>olá</p>", encoding="utf-8")
    c, _ = montar(pasta_web=tmp_path)
    assert c.get("/", headers=AUTH).content == "<p>olá</p>".encode()


@pytest.mark.parametrize("rota", ["/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect", "/nao-existe", "/estado/"])
def test_rotas_desconhecidas_ou_desligadas_dao_404_em_portugues(rota):
    c, _ = montar()
    for cab in ({}, AUTH):
        r = c.get(rota, headers=cab, follow_redirects=False)
        assert r.status_code == 404 and corpo_json(r) == {"detalhe": A.M_NAO_ENCONTRADO}, rota


@pytest.mark.parametrize("metodo,rota", [("POST", "/estado"), ("GET", "/perguntar"), ("GET", "/atividade"), ("DELETE", "/estado"),
                                         ("POST", "/saude"), ("POST", "/")])
def test_metodo_errado_da_405_em_portugues(metodo, rota):
    c, banco = montar()
    r = c.request(metodo, rota, headers=AUTH)
    assert r.status_code == 405 and corpo_json(r) == {"detalhe": A.M_METODO} and "allow" in r.headers
    assert banco.chamadas == []


@pytest.mark.parametrize("metodo,rota", [("GET", "/saude"), ("GET", "/estado"), ("POST", "/perguntar"), ("GET", "/nao-existe"),
                                         ("GET", "/")])
def test_toda_resposta_tem_os_cabecalhos_basicos(metodo, rota):
    c, _ = montar()
    r = c.request(metodo, rota, headers=AUTH, content=b"{}")
    assert r.headers["cache-control"] == "no-store" and r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"


def test_o_app_do_modulo_nao_le_nada_ao_importar(monkeypatch):
    monkeypatch.delenv(A.VARIAVEL_SENHA, raising=False)
    assert isinstance(A.app, FastAPI)
    c = TestClient(A.app, raise_server_exceptions=False)
    assert c.get("/saude").json() == {"ok": True}
    assert c.get("/estado", headers=AUTH).status_code == 503


# ======================================================================================
# GET /estado
# ======================================================================================
def test_estado_igual_ao_montar_estado():
    c, banco = montar()
    banco.poe_leitura(atras=20, temp=27.4, umid=52.0, ldr=2000)
    banco.poe_aviso(600, "estudo")
    r = c.get("/estado", headers=AUTH)
    esperado = es.montar_estado(Leitura(TS - 20, 27.4, 52.0, 2000), ROTINA, [(TS - 600, "estudo")], AGORA, CFG)
    corpo = corpo_json(r)
    assert r.status_code == 200 and {k: corpo[k] for k in esperado} == json.loads(json.dumps(esperado))
    assert set(r.json()) == {"leitura", "contexto", "linha_do_dia", "atividades", "aviso", "memoria", "hoje",
                             "agora_ts", "semana_rotina"}
    assert corpo["memoria"] == {} and corpo["hoje"] == AGORA.date().isoformat() and len(corpo["semana_rotina"]) == 7
    assert r.json()["contexto"]["atividade"] == "estudo" and r.json()["contexto"]["origem"] == "aviso"


def test_estado_com_banco_vazio_tem_leitura_nula():
    c, _ = montar()
    r = c.get("/estado", headers=AUTH)
    assert r.status_code == 200 and r.json()["leitura"] is None
    assert r.json()["contexto"]["atividade"] == "faculdade" and r.json()["contexto"]["origem"] == "rotina"


def test_estado_usa_o_relogio_injetado():
    c, _ = montar(relogio=lambda: datetime(2026, 11, 24, 9, 5, tzinfo=ro.FUSO_LOCAL))
    ctx = c.get("/estado", headers=AUTH).json()["contexto"]
    assert ctx["hora_local"] == "09:05" and ctx["dia_semana"] == "ter"


def test_estado_pede_so_os_avisos_da_validade_da_rotina():
    c, banco = montar()
    c.get("/estado", headers=AUTH)
    leitura, avisos, memoria = banco.chamadas
    assert memoria[1] == ["memoria"]
    assert leitura[1] == ["leituras"] and leitura[2]["limitToLast"] == "5"
    assert avisos[1] == ["atividades"] and avisos[2]["startAt"] == f'"{TS - 4 * 3600}"'


def test_aviso_vencido_nao_vale_mais():
    sem_bloco_hoje = carregar_rotina({"aviso_validade_h": 4, "blocos": [bloco("dom", "08:00", "09:00", "descanso")]})
    c, banco = montar(rotina=sem_bloco_hoje)       # nenhum bloco começa na janela, então só a validade decide
    banco.poe_aviso(4 * 3600 + 60, "estudo")                 # 4 h 1 min atrás, validade de 4 h
    assert c.get("/estado", headers=AUTH).json()["contexto"]["origem"] == "livre"
    banco.poe_aviso(4 * 3600 - 60, "academia")               # 3 h 59 min atrás
    ctx = c.get("/estado", headers=AUTH).json()["contexto"]
    assert (ctx["atividade"], ctx["origem"]) == ("academia", "aviso")


def test_aviso_so_com_atividade_valida_conta():
    c, banco = montar()
    banco.poe_aviso(60, "hackear")                 # nome válido como texto, mas que nenhum botão nem a rotina conhecem
    assert c.get("/estado", headers=AUTH).json()["contexto"]["origem"] == "rotina"


def test_o_token_do_firebase_e_reaproveitado_entre_pedidos():
    c, banco = montar()
    for _ in range(3):
        assert c.get("/estado", headers=AUTH).status_code == 200
    assert banco.logins == 1 and len(banco.chamadas) == 9          # leituras + avisos + memória, 3 vezes


@pytest.mark.parametrize("so_em", [None, "leituras", "atividades"])
@pytest.mark.parametrize("falha", [ErroFirebase("sem conexão"), "http500"])
def test_firebase_fora_do_ar_da_503_sem_detalhes(falha, so_em):
    c, banco = montar()
    banco.falha, banco.falha_so_em = falha, so_em
    r = c.get("/estado", headers=AUTH)
    assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_FIREBASE}


def test_erro_inesperado_da_500_generico_e_sem_vazar_nada():
    c, banco = montar()
    banco.falha = RuntimeError(f"explodiu com {TOKEN} e {SENHA_FB}")
    r = c.get("/estado", headers=AUTH)
    assert r.status_code == 500 and corpo_json(r) == {"detalhe": A.M_INTERNO}
    assert not any(s in r.text or s in str(r.headers) for s in SEGREDOS)


def test_firebase_nao_configurado_da_503_e_nao_lista_variaveis():
    c, _ = montar(firebase=None, env={A.VARIAVEL_SENHA: SENHA})
    r = c.get("/estado", headers=AUTH)
    assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_SEM_FIREBASE} and "FIREBASE" not in r.text


def test_firebase_configurado_so_por_variaveis_de_ambiente(monkeypatch):
    banco = Banco()
    banco.poe_leitura()
    original = ClienteFirebase.de_ambiente.__func__
    monkeypatch.setattr(ClienteFirebase, "de_ambiente",
                        classmethod(lambda cls, env=None, http=None, relogio=None: original(cls, env, http=banco, relogio=lambda: float(TS))))
    env = {A.VARIAVEL_SENHA: SENHA, "FIREBASE_API_KEY": API_KEY, "FIREBASE_EMAIL": EMAIL, "FIREBASE_SENHA": SENHA_FB}
    c, _ = montar(firebase=None, env=env)
    r = c.get("/estado", headers=AUTH)
    assert r.status_code == 200 and r.json()["leitura"]["temp_c"] == 27.4


def test_firebase_so_e_construido_uma_vez(monkeypatch):
    construcoes = []
    original = ClienteFirebase.de_ambiente.__func__
    banco = Banco()

    def falso(cls, env=None, http=None, relogio=None):
        construcoes.append(1)
        return original(cls, env, http=banco, relogio=lambda: float(TS))
    monkeypatch.setattr(ClienteFirebase, "de_ambiente", classmethod(falso))
    env = {A.VARIAVEL_SENHA: SENHA, "FIREBASE_API_KEY": API_KEY, "FIREBASE_EMAIL": EMAIL, "FIREBASE_SENHA": SENHA_FB}
    c, _ = montar(firebase=None, env=env)
    for _ in range(3):
        c.get("/estado", headers=AUTH)
    assert len(construcoes) == 1 and banco.logins == 1


def test_firebase_sem_configuracao_tenta_de_novo_no_pedido_seguinte():
    env = {A.VARIAVEL_SENHA: SENHA}
    c, _ = montar(firebase=None, env=env)
    assert c.get("/estado", headers=AUTH).status_code == 503
    env.update(FIREBASE_API_KEY=API_KEY, FIREBASE_EMAIL=EMAIL, FIREBASE_SENHA=SENHA_FB)
    # agora a configuração existe: o cliente é construído (o http de verdade vai falhar sem rede, mas já não é "sem configuração")
    r = c.get("/estado", headers=AUTH)
    assert r.json()["detalhe"] != A.M_SEM_FIREBASE


# ======================================================================================
# Configuração (config.yaml e rotina.yaml)
# ======================================================================================
def test_config_real_do_projeto_e_valida():
    cfg = A.carregar_config()
    assert cfg["temperatura_c"]["limites"] == [26, 31] and cfg["luz"]["invertido"] is False


def _yaml(tmp_path, texto):
    p = tmp_path / "config.yaml"
    p.write_text(texto, encoding="utf-8")
    return p


BOM = "temperatura_c: {limites: [26, 31]}\numidade_pct: {limites: [30, 60]}\nluz: {invertido: false, limites: [1200, 2800]}\n"


def test_carregar_config_aceita_o_basico(tmp_path):
    assert A.carregar_config(_yaml(tmp_path, BOM))["umidade_pct"]["limites"] == [30, 60]
    assert A.carregar_config(_yaml(tmp_path, BOM.replace("invertido: false, ", "")))["luz"]["limites"] == [1200, 2800]
    assert A.carregar_config(_yaml(tmp_path, BOM.replace("[26, 31]", "[26.5, 31.5]")))["temperatura_c"]["limites"] == [26.5, 31.5]


@pytest.mark.parametrize("texto,trecho", [
    ("- 1\n- 2\n", "dicionário"), ("", "dicionário"), ("temperatura_c: [", "YAML inválido"),
    (BOM.replace("temperatura_c: {limites: [26, 31]}\n", ""), "temperatura_c.limites"),
    (BOM.replace("[26, 31]", "[26]"), "temperatura_c.limites"),
    (BOM.replace("[26, 31]", "[26, 31, 35]"), "temperatura_c.limites"),
    (BOM.replace("[26, 31]", "[31, 26]"), "temperatura_c.limites"),
    (BOM.replace("[26, 31]", "[26, 26]"), "temperatura_c.limites"),
    (BOM.replace("[26, 31]", "['a', 'b']"), "temperatura_c.limites"),
    (BOM.replace("[26, 31]", "[true, 31]"), "temperatura_c.limites"),
    (BOM.replace("[26, 31]", "[.nan, 31]"), "temperatura_c.limites"),
    (BOM.replace("[26, 31]", "[26, .inf]"), "temperatura_c.limites"),
    (BOM.replace("[30, 60]", "30"), "umidade_pct.limites"),
    (BOM.replace("umidade_pct: {limites: [30, 60]}", "umidade_pct: 5"), "umidade_pct.limites"),
    (BOM.replace("[1200, 2800]", "[2800, 1200]"), "luz.limites"),
    (BOM.replace("invertido: false", "invertido: sim"), "luz.invertido"),
    (BOM.replace("invertido: false", "invertido: 1"), "luz.invertido"),
])
def test_carregar_config_recusa(tmp_path, texto, trecho):
    with pytest.raises(ValueError, match=trecho):
        A.carregar_config(_yaml(tmp_path, texto))


def test_carregar_config_arquivo_inexistente(tmp_path):
    with pytest.raises(OSError):
        A.carregar_config(tmp_path / "nao-existe.yaml")


@pytest.mark.parametrize("erro", [OSError("sumiu"), ValueError("config.yaml: ruim")])
def test_config_com_problema_da_503_e_se_recupera(monkeypatch, erro):
    estado = {"quebrado": True, "chamadas": 0}

    def falso():
        estado["chamadas"] += 1
        if estado["quebrado"]:
            raise erro
        return CFG
    monkeypatch.setattr(A, "carregar_config", falso)
    c, _ = montar(cfg=None)
    r = c.get("/estado", headers=AUTH)
    assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_CONFIG} and "sumiu" not in r.text and "ruim" not in r.text
    estado["quebrado"] = False
    assert c.get("/estado", headers=AUTH).status_code == 200
    c.get("/estado", headers=AUTH)
    assert estado["chamadas"] == 2                          # a falha não ficou guardada; o sucesso, sim


def test_config_real_e_usada_quando_nao_injetada():
    c, banco = montar(cfg=None)
    banco.poe_leitura(temp=33.0)
    assert c.get("/estado", headers=AUTH).status_code == 200


def test_rotina_real_e_usada_quando_nao_injetada():
    c, _ = montar(rotina=None)
    r = c.get("/estado", headers=AUTH)
    assert r.status_code == 200 and r.json()["linha_do_dia"] is not None


def test_rotina_com_problema_da_503(monkeypatch, tmp_path):
    ruim = tmp_path / "rotina.yaml"
    ruim.write_text("blocos: [", encoding="utf-8")
    monkeypatch.setattr(A, "CAMINHO_ROTINA", ruim)
    c, _ = montar(rotina=None)
    r = c.get("/estado", headers=AUTH)
    assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_CONFIG} and str(tmp_path) not in r.text
    monkeypatch.setattr(A, "CAMINHO_ROTINA", tmp_path / "nao-existe.yaml")
    assert c.get("/estado", headers=AUTH).status_code == 503


# ======================================================================================
# POST /perguntar
# ======================================================================================
def perguntar(c, texto, headers=AUTH, **kw):
    return c.post("/perguntar", headers=headers, content=json.dumps({"texto": texto}).encode(), **kw)


def test_pergunta_de_temperatura():
    c, banco = montar()
    banco.poe_leitura(temp=28.0, umid=52.0, ldr=2000)
    r = perguntar(c, "Está calor?")
    assert r.status_code == 200
    assert corpo_json(r) == {
        "resposta": "A temperatura está em cerca de 28 °C, quente. Vale ventilar o ambiente e beber água.",
        "origem_resposta": "provisorio",
        "incerteza": "Resposta por regras, não pelo modelo treinado. DHT11: erro típico de ±2 °C e ±5 % de umidade.",
        "intencao": "temperatura",
    }


def test_pergunta_sem_leitura_nao_inventa_numero():
    c, _ = montar()
    r = perguntar(c, "Está calor?")
    assert r.status_code == 200 and r.json()["resposta"].startswith("Ainda não chegou nenhuma leitura")


def test_pergunta_de_rotina_enxerga_o_aviso_do_usuario():
    c, banco = montar()
    banco.poe_aviso(120, "academia")
    assert "Você avisou que está em academia." in perguntar(c, "Qual a próxima atividade?").json()["resposta"]


def test_responder_injetado_recebe_texto_estado_e_config():
    vistos = []

    def meu(texto, estado, cfg):
        vistos.append((texto, estado, cfg))
        return {"resposta": "oi do modelo", "origem_resposta": "modelo", "incerteza": "teste", "intencao": "x"}
    c, banco = montar(responder=meu)
    banco.poe_leitura()
    r = perguntar(c, "  Olá?  ")
    assert corpo_json(r) == {"resposta": "oi do modelo", "origem_resposta": "modelo", "incerteza": "teste", "intencao": "x"}
    texto, estado, cfg = vistos[0]
    assert texto == "  Olá?  " and cfg is CFG and set(estado) == {"leitura", "contexto", "linha_do_dia", "atividades",
                                                                  "aviso", "memoria", "hoje", "agora_ts", "semana_rotina"}
    assert estado["leitura"]["temp_c"] == 27.4


def test_bloqueante_roda_fora_do_laco_de_eventos():
    nomes = []

    def meu(texto, estado, cfg):
        nomes.append(threading.current_thread().name)
        return {"resposta": "ok", "origem_resposta": "provisorio", "incerteza": "", "intencao": "x"}
    c, _ = montar(responder=meu)
    perguntar(c, "oi")
    assert nomes and nomes[0].startswith("AnyIO worker")


@pytest.mark.parametrize("corpo,msg", [
    (b"", A.M_JSON), (b"nao e json", A.M_JSON), (b"{", A.M_JSON), (b"\xff\xfe\xfd", A.M_JSON),
    (b"[" * 8000, A.M_JSON),                                          # aninhamento profundo demais
    (b"[]", A.M_SEM_TEXTO), (b'"calor"', A.M_SEM_TEXTO), (b"5", A.M_SEM_TEXTO), (b"null", A.M_SEM_TEXTO),
    (b"{}", A.M_SEM_TEXTO), (b'{"pergunta": "calor"}', A.M_SEM_TEXTO), (b'{"texto": 5}', A.M_SEM_TEXTO),
    (b'{"texto": null}', A.M_SEM_TEXTO), (b'{"texto": ["calor"]}', A.M_SEM_TEXTO), (b'{"texto": NaN}', A.M_SEM_TEXTO),
    (b'{"texto": ""}', A.M_TEXTO_VAZIO), (b'{"texto": "   \\n\\t "}', A.M_TEXTO_VAZIO),
    (json.dumps({"texto": "a" * 1001}).encode(), A.M_TEXTO_LONGO),
])
def test_pergunta_invalida_da_422_e_nem_chama_o_firebase(corpo, msg):
    c, banco = montar()
    r = c.post("/perguntar", headers=AUTH, content=corpo)
    assert r.status_code == 422 and corpo_json(r) == {"detalhe": msg}
    assert banco.chamadas == [] and banco.logins == 0


@pytest.mark.parametrize("tamanho,aceita", [(1000, True), (1001, False)])
def test_limite_de_tamanho_da_pergunta(tamanho, aceita):
    c, _ = montar()
    r = perguntar(c, "a" * tamanho)
    assert (r.status_code == 200) is aceita and (aceita or r.json() == {"detalhe": A.M_TEXTO_LONGO})


def test_pergunta_com_mil_caracteres_de_dois_bytes_cabe_no_corpo():
    c, _ = montar()
    assert perguntar(c, "é" * 1000).status_code == 200      # ~2 KB no fio, abaixo do limite de 8 KB


def _com_espacos(total):
    base = b'{"texto":"calor"}'
    return base + b" " * (total - len(base))


@pytest.mark.parametrize("total,status", [(A.MAX_CORPO, 200), (A.MAX_CORPO + 1, 413)])
def test_limite_do_corpo_com_content_length(total, status):
    c, banco = montar()
    r = c.post("/perguntar", headers=AUTH, content=_com_espacos(total))
    assert r.status_code == status
    if status == 413:
        assert corpo_json(r) == {"detalhe": A.M_GRANDE} and banco.chamadas == []


@pytest.mark.parametrize("total,status", [(A.MAX_CORPO, 200), (A.MAX_CORPO + 1, 413)])
def test_limite_do_corpo_sem_content_length(total, status):
    c, _ = montar()
    corpo = _com_espacos(total)
    pedacos = (corpo[i:i + 1000] for i in range(0, len(corpo), 1000))          # corpo em pedaços, sem Content-Length
    r = c.post("/perguntar", headers=AUTH, content=pedacos)
    assert r.status_code == status


def test_content_length_mentiroso_nao_burla_o_limite():
    c, _ = montar()
    r = c.post("/perguntar", headers={**AUTH, "Content-Length": "10"}, content=b"")
    assert r.status_code in (200, 400, 413, 422)             # o servidor/cliente podem recusar antes; nunca 5xx
    grande = c.post("/perguntar", headers=AUTH, content=b" " * (A.MAX_CORPO * 4))
    assert grande.status_code == 413


def test_pergunta_nao_precisa_de_content_type():
    c, _ = montar()
    r = c.post("/perguntar", headers=AUTH, content='{"texto": "Está calor?"}'.encode())
    assert r.status_code == 200 and r.json()["intencao"] == "temperatura"


def test_pergunta_com_acentos_e_emoji():
    c, _ = montar()
    assert perguntar(c, "Será que está muito quente aqui? 🥵").json()["intencao"] == "temperatura"


@pytest.mark.parametrize("texto", ["<script>alert(1)</script> calor", "{{7*7}} ${jndi:ldap://x} calor", "calor \u202e"])
def test_pergunta_nunca_volta_na_resposta(texto):
    c, banco = montar()
    banco.poe_leitura()
    r = perguntar(c, texto)
    assert r.status_code == 200 and "script" not in r.text and "jndi" not in r.text and "7*7" not in r.text


def test_erro_de_validacao_nao_repete_o_texto():
    c, _ = montar()
    r = perguntar(c, "segredo-do-usuario" * 100)
    assert r.status_code == 422 and "segredo-do-usuario" not in r.text


@pytest.mark.parametrize("falha", [ErroFirebase("fora"), "http500"])
def test_pergunta_com_firebase_fora_do_ar_da_503(falha):
    c, banco = montar()
    banco.falha = falha
    r = perguntar(c, "Está calor?")
    assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_FIREBASE}


def test_erro_do_responder_da_500_generico():
    def quebrado(texto, estado, cfg):
        raise RuntimeError(f"bug com {TOKEN}")
    c, _ = montar(responder=quebrado)
    r = perguntar(c, "oi")
    assert r.status_code == 500 and corpo_json(r) == {"detalhe": A.M_INTERNO} and TOKEN not in r.text


# ======================================================================================
# POST /atividade
# ======================================================================================
def avisar(c, atividade, headers=AUTH):
    return c.post("/atividade", headers=headers, content=json.dumps({"atividade": atividade}).encode())


def test_atividade_grava_no_firebase_e_aparece_no_estado():
    c, banco = montar()
    r = avisar(c, "academia")
    assert r.status_code == 200 and corpo_json(r) == {"ok": True}
    assert banco.atividades == {str(TS): {"atividade": "academia"}}
    ctx = c.get("/estado", headers=AUTH).json()["contexto"]
    assert (ctx["atividade"], ctx["origem"]) == ("academia", "aviso")


@pytest.mark.parametrize("atividade", es.ATIVIDADES_PADRAO)
def test_todo_botao_padrao_e_aceito(atividade):
    c, banco = montar()
    assert avisar(c, atividade).status_code == 200 and banco.atividades[str(TS)] == {"atividade": atividade}


def test_atividade_so_da_rotina_tambem_e_aceita():
    rotina = carregar_rotina({"blocos": [bloco("seg", "08:00", "09:00", "se_arrumar")]})
    c, banco = montar(rotina=rotina)
    assert avisar(c, "se_arrumar").status_code == 200 and banco.atividades[str(TS)] == {"atividade": "se_arrumar"}
    c2, banco2 = montar()                                       # na rotina padrão do teste ela não existe
    assert avisar(c2, "se_arrumar").status_code == 422 and banco2.atividades == {}


@pytest.mark.parametrize("nome", ["hackear", "ACADEMIA", "Academia", " academia", "academia ", "academia\n", "../x", "a/b", "livre", "",
                                  "academia" * 10, "açademia"])
def test_atividade_desconhecida_da_422_e_nada_e_gravado(nome):
    c, banco = montar()
    r = avisar(c, nome)
    assert r.status_code == 422 and corpo_json(r) == {"detalhe": A.M_ATIVIDADE}
    assert banco.atividades == {} and banco.chamadas == []


@pytest.mark.parametrize("corpo,msg", [
    (b"", A.M_JSON), (b"x", A.M_JSON), (b"[]", A.M_SEM_ATIVIDADE), (b"{}", A.M_SEM_ATIVIDADE),
    (b'{"atividade": 5}', A.M_SEM_ATIVIDADE), (b'{"atividade": null}', A.M_SEM_ATIVIDADE), (b'{"atividade": ["estudo"]}', A.M_SEM_ATIVIDADE),
    (b'{"texto": "estudo"}', A.M_SEM_ATIVIDADE),
])
def test_corpo_invalido_da_422(corpo, msg):
    c, banco = montar()
    r = c.post("/atividade", headers=AUTH, content=corpo)
    assert r.status_code == 422 and corpo_json(r) == {"detalhe": msg} and banco.atividades == {}


def test_atividade_com_corpo_grande_da_413():
    c, banco = montar()
    assert c.post("/atividade", headers=AUTH, content=b" " * (A.MAX_CORPO + 1)).status_code == 413
    assert banco.chamadas == []


@pytest.mark.parametrize("falha", [ErroFirebase("fora"), "http500"])
def test_atividade_com_firebase_fora_do_ar_da_503(falha):
    c, banco = montar()
    banco.falha = falha
    r = avisar(c, "estudo")
    assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_FIREBASE}


def test_relogio_do_servidor_errado_da_503_e_nao_grava():
    c, banco = montar(firebase=ClienteFirebase(API_KEY, EMAIL, SENHA_FB, "x.firebaseio.com", http=Banco(),
                                               relogio=lambda: float(bf.TS_MINIMO - 1)))
    r = avisar(c, "estudo")
    assert r.status_code == 503 and corpo_json(r) == {"detalhe": A.M_FIREBASE}


def test_avisar_duas_vezes_em_segundos_diferentes_mantem_os_dois():
    banco = Banco()
    relogio = {"t": float(TS)}
    fb = ClienteFirebase(API_KEY, EMAIL, SENHA_FB, "x.firebaseio.com", http=banco, relogio=lambda: relogio["t"])
    c, _ = montar(banco, firebase=fb)
    avisar(c, "estudo")
    relogio["t"] += 1
    avisar(c, "academia")
    assert banco.atividades == {str(TS): {"atividade": "estudo"}, str(TS + 1): {"atividade": "academia"}}


# ======================================================================================
# Segredos e logs
# ======================================================================================
def test_nenhum_segredo_aparece_em_nenhuma_resposta_nem_no_log(caplog):
    caplog.set_level(logging.DEBUG)
    c, banco = montar()
    banco.poe_leitura()
    respostas = [
        c.get("/estado", headers=AUTH), c.get("/", headers=AUTH), perguntar(c, "Está calor?"), avisar(c, "estudo"),
        c.get("/estado"), c.get("/estado", headers=basic("errada-123456")), c.get("/nada", headers=AUTH),
    ]
    banco.falha = ErroFirebase("falhou")
    respostas += [c.get("/estado", headers=AUTH), perguntar(c, "oi"), avisar(c, "estudo")]
    banco.falha = RuntimeError(f"bug {TOKEN}")
    respostas.append(c.get("/estado", headers=AUTH))
    for r in respostas:
        blob = r.text + str(dict(r.headers))
        assert not any(s in blob for s in (SENHA, API_KEY, SENHA_FB, TOKEN)), r.url
    assert not any(s in caplog.text for s in (SENHA, API_KEY, SENHA_FB)), "segredo no log"


def test_pergunta_nao_e_registrada_no_log(caplog):
    caplog.set_level(logging.DEBUG)
    c, banco = montar()
    banco.falha = ErroFirebase("fora")
    perguntar(c, "minha-pergunta-particular")
    assert "minha-pergunta-particular" not in caplog.text


# ======================================================================================
# Uso local
# ======================================================================================
def test_main_sobe_o_uvicorn_so_em_localhost(monkeypatch):
    import uvicorn
    chamadas = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: chamadas.append((a, kw)))
    monkeypatch.delenv("PORT", raising=False)
    A.main()
    monkeypatch.setenv("PORT", "9100")
    A.main()
    assert chamadas == [(("servidor.app:app",), {"host": "127.0.0.1", "port": 8000}),
                        (("servidor.app:app",), {"host": "127.0.0.1", "port": 9100})]


# ======================================================================================
# Reforços (mutação): constantes documentadas, mensagens de status e erros fora das rotas
# ======================================================================================
def test_limites_documentados():
    assert A.MAX_CORPO == 8192 and A.MAX_TEXTO == 1000 and A.SENHA_MIN == 8


@pytest.mark.parametrize("status,msg", [(404, A.M_NAO_ENCONTRADO), (405, A.M_METODO), (400, "Pedido não aceito."),
                                        (413, "Pedido não aceito."), (499, "Pedido não aceito."), (500, A.M_INTERNO),
                                        (503, A.M_INTERNO)])
def test_mensagem_padrao_por_status(status, msg):
    assert A._resposta_padrao_http(status) == msg


def test_relogio_antes_de_1970_mais_validade_nao_derruba_o_estado():
    muito_cedo = datetime(1970, 1, 1, 1, 0, tzinfo=ro.FUSO_LOCAL)       # timestamp 14400 s - 4 h = 0; um pouco antes seria negativo
    for relogio in (muito_cedo, datetime(1970, 1, 1, 0, 30, tzinfo=ro.FUSO_LOCAL)):
        c, banco = montar(relogio=lambda r=relogio: r)
        assert c.get("/estado", headers=AUTH).status_code == 200
        assert banco.chamadas[1][2]["startAt"] == '"0"'


def test_erro_ao_montar_a_resposta_fora_do_firebase_tambem_da_500_generico():
    def com_nan(texto, estado, cfg):
        return {"resposta": float("nan"), "origem_resposta": "provisorio", "incerteza": "", "intencao": "x"}
    c, _ = montar(responder=com_nan)
    r = perguntar(c, "oi")
    assert r.status_code == 500 and corpo_json(r) == {"detalhe": A.M_INTERNO}
    assert r.headers["cache-control"] == "no-store"


def test_validade_do_aviso_vem_da_rotina_e_nao_de_um_numero_fixo():
    for horas in (1, 6):
        rotina = carregar_rotina({"aviso_validade_h": horas, "blocos": [bloco("dom", "08:00", "09:00", "descanso")]})
        c, banco = montar(rotina=rotina)
        c.get("/estado", headers=AUTH)
        assert banco.chamadas[1][2]["startAt"] == f'"{TS - horas * 3600}"'


@pytest.mark.parametrize("anunciado", [b"-1", b"1e3", b"abc", b"", b"  ", b"99999999999999999999999"])
def test_content_length_estranho_nunca_da_erro_de_servidor(anunciado):
    c, _ = montar()
    r = c.post("/perguntar", headers={**AUTH, "Content-Length": anunciado}, content=b'{"texto": "calor"}')
    assert r.status_code < 500


def _status_via_asgi(cabecalho_content_length: bytes, corpo: bytes = b'{"texto": "calor"}') -> int:
    """Chama o app direto pelo protocolo ASGI, com bytes de cabeçalho que o cliente HTTP de teste não deixa mandar."""
    import asyncio
    cabecalhos = [(b"authorization", AUTH["Authorization"].encode()), (b"content-length", cabecalho_content_length)]
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/perguntar", "raw_path": b"/perguntar", "query_string": b"", "headers": cabecalhos,
             "client": ("teste", 1), "server": ("teste", 80)}
    mensagens, entregue = [], []

    async def receive():
        if not entregue:
            entregue.append(1)
            return {"type": "http.request", "body": corpo, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(mensagem):
        mensagens.append(mensagem)
    asyncio.run(A.criar_app(senha=SENHA, cfg=CFG, rotina=ROTINA, relogio=lambda: AGORA,
                            firebase=ClienteFirebase(API_KEY, EMAIL, SENHA_FB, "x.firebaseio.com", http=Banco(),
                                                     relogio=lambda: float(TS)))(scope, receive, send))
    return next(m["status"] for m in mensagens if m["type"] == "http.response.start")


@pytest.mark.parametrize("anunciado", ["²".encode("latin-1"), b"\xd9\xa3", b"\xb9", "٣".encode("utf-8"), b"1\xb2"])
def test_content_length_com_digitos_nao_ascii_nao_derruba_o_servidor(anunciado):
    assert _status_via_asgi(anunciado) < 500


def test_content_length_acima_do_limite_e_recusado_antes_de_ler_o_corpo():
    assert _status_via_asgi(str(A.MAX_CORPO + 1).encode()) == 413          # o corpo real tem 18 bytes: só o cabeçalho acusa
    assert _status_via_asgi(str(A.MAX_CORPO).encode()) == 200


def test_json_que_estoura_a_recursao_da_422(monkeypatch):
    import types

    def estoura(_):
        raise RecursionError("fundo demais")
    monkeypatch.setattr(A, "json", types.SimpleNamespace(loads=estoura, dumps=json.dumps))
    c, _ = montar()
    r = c.post("/perguntar", headers=AUTH, content=b"[]")
    assert r.status_code == 422 and corpo_json(r) == {"detalhe": A.M_JSON}


# ======================================================================================
# Atividade contada na conversa (o modelo devolve `atividade_relatada`; o servidor registra)
# ======================================================================================
def _responder_que_devolve(**extra):
    base = {"resposta": "Entendi.", "origem_resposta": "modelo", "incerteza": "x", "intencao": "relato"}
    return lambda texto, estado, cfg: {**base, **extra}


def test_relato_registra_a_atividade_e_nao_expoe_a_chave_interna():
    c, banco = montar(responder=_responder_que_devolve(atividade_relatada="estudo"))
    banco.poe_leitura()
    r = c.post("/perguntar", json={"texto": "oi estou estudando"}, headers=AUTH)
    j = corpo_json(r)
    assert r.status_code == 200 and j["atividade_registrada"] is True and "atividade_relatada" not in j
    assert [v for v in banco.atividades.values()] == [{"atividade": "estudo"}]


def test_relato_de_atividade_desconhecida_nao_grava_e_nao_da_erro():
    c, banco = montar(responder=_responder_que_devolve(atividade_relatada="hackear"))
    banco.poe_leitura()
    j = corpo_json(c.post("/perguntar", json={"texto": "oi"}, headers=AUTH))
    assert j["atividade_registrada"] is False and banco.atividades == {}


def test_relato_com_firebase_recusando_a_escrita_devolve_a_resposta_mesmo_assim():
    class SemEscrita(Banco):
        def __call__(self, metodo, url, corpo=None, cabecalhos=None):
            if metodo == "PUT":
                raise ErroFirebase("fora do ar")
            return super().__call__(metodo, url, corpo, cabecalhos)

    banco = SemEscrita()
    banco.poe_leitura()
    c, _ = montar(banco, responder=_responder_que_devolve(atividade_relatada="estudo"))
    r = c.post("/perguntar", json={"texto": "oi"}, headers=AUTH)
    assert r.status_code == 200 and corpo_json(r)["resposta"] == "Entendi." and corpo_json(r)["atividade_registrada"] is False


@pytest.mark.parametrize("extra", [{}, {"atividade_relatada": None}, {"atividade_relatada": ""}])
def test_sem_relato_nada_e_gravado_e_nao_aparece_atividade_registrada(extra):
    c, banco = montar(responder=_responder_que_devolve(**extra))
    banco.poe_leitura()
    j = corpo_json(c.post("/perguntar", json={"texto": "oi"}, headers=AUTH))
    assert "atividade_registrada" not in j and "atividade_relatada" not in j and banco.atividades == {}


def test_o_app_do_modulo_usa_o_responder_padrao_com_modelo_e_reserva():
    from servidor.respostas_modelo import ResponderPadrao
    assert isinstance(A.app, FastAPI)
    # o responder padrão do módulo é criado sem ler arquivo nenhum
    assert ResponderPadrao()._responder is None



# ======================================================================================
# Memória da Aura (versão 3)
# ======================================================================================
PROPOSTA = {"tipo": "professores", "item": {"materia": "MLOps", "prof": "Gabriel"}}


def test_memoria_confirmada_e_gravada_e_vira_conversa_de_treino():
    c, banco = montar()
    r = c.post("/memoria", headers=AUTH, json={"proposta": PROPOSTA, "fala": "meu professor de MLOps é o Gabriel",
                                               "ficha": ["f_materia", "<c3>", "f_prof", "<c6>", "nao_existe"]})
    assert r.status_code == 200 and r.json()["ok"] is True
    guardado = list(banco.memoria["professores"].values())[0]
    assert guardado["materia"] == "MLOps" and guardado["prof"] == "Gabriel" and guardado["criado_ts"] == TS
    conversa = list(banco.conversas.values())[0]
    assert conversa["fala"].startswith("meu professor") and conversa["tipo"] == "professores"
    assert conversa["ficha"] == []                     # ficha com token estranho não vira treino


@pytest.mark.parametrize("corpo", [{}, {"proposta": {"tipo": "senhas", "item": {}}},
                                   {"proposta": {"tipo": "professores", "item": {"materia": "<script>", "prof": "x"}}},
                                   {"proposta": {"tipo": "eventos", "item": {"oque": "igreja", "data": "ontem"}}},
                                   {"proposta": {"tipo": "aulas", "item": {"materia": "Cálculo", "dia": "xx"}}}])
def test_memoria_invalida_e_recusada_sem_gravar(corpo):
    c, banco = montar()
    r = c.post("/memoria", headers=AUTH, json=corpo)
    assert r.status_code == 422 and corpo_json(r) == {"detalhe": A.M_MEMORIA} and banco.memoria == {}


def test_memoria_exige_senha():
    c, banco = montar()
    assert c.post("/memoria", json={"proposta": PROPOSTA}).status_code == 401 and banco.memoria == {}


def test_estado_traz_a_memoria_e_plano_para_agora_vira_aviso():
    c, banco = montar()
    hoje = AGORA.date().isoformat()
    from ia.contexto import periodo_de_hora
    periodo = periodo_de_hora(AGORA.hour)
    if periodo == "madrugada":
        pytest.skip("o relógio dos testes está de madrugada")
    banco.memoria = {"eventos": {"-a": {"oque": "academia", "data": hoje, "periodo": periodo, "hora": None}}}
    e = c.get("/estado", headers=AUTH).json()
    assert e["memoria"]["eventos"]["-a"]["oque"] == "academia"
    assert e["contexto"]["atividade"] == "academia" and e["contexto"]["origem"] == "aviso"


def test_memoria_fora_do_ar_nao_derruba_o_estado():
    c, banco = montar()
    banco.falha, banco.falha_so_em = "http500", "memoria"
    r = c.get("/estado", headers=AUTH)
    assert r.status_code == 200 and r.json()["memoria"] == {}
