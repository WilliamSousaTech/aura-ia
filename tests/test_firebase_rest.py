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


def test_relogio_que_anda_para_tras_renova():
    rel = Relogio()
    http = Roteiro(login_ok("T1"), (200, "null"), login_ok("T2"), (200, "null"))
    c = cliente(http, rel)
    c.ultima_leitura()
    rel.t -= 5
    c.ultima_leitura()
    assert http.metodos() == ["POST", "GET", "POST", "GET"]


def test_validade_do_token_e_menor_que_a_do_firebase():
    assert fr.VALIDADE_TOKEN_S < 3600


def test_401_faz_novo_login_e_repete_uma_vez():
    http = Roteiro(login_ok("T1"), (401, '{"error":"Auth token is expired"}'), login_ok("T2"), (200, banco_leituras(T0)))
    leitura = cliente(http).ultima_leitura()
    assert leitura == Leitura(T0, 27.0, 50.0, 100)
    assert http.metodos() == ["POST", "GET", "POST", "GET"]
    assert http.consulta(1)["auth"] == ["T1"] and http.consulta(3)["auth"] == ["T2"]


def test_401_duas_vezes_levanta_erro_sem_laco():
    http = Roteiro(login_ok(), (401, '{"error":"Permission denied"}'), login_ok(), (401, '{"error":"Permission denied"}'))
    with pytest.raises(ErroFirebase, match=r"leitura falhou: HTTP 401 \(Permission denied\)"):
        cliente(http).ultima_leitura()
    assert len(http.chamadas) == 4


def test_401_no_put_repete_o_mesmo_corpo():
    http = Roteiro(login_ok("T1"), (401, '{"error":"x"}'), login_ok("T2"), (200, '{"atividade":"estudo"}'))
    c = cliente(http)
    assert c.registrar_atividade("estudo", VALIDAS) == T0
    assert http.chamadas[1][2] == http.chamadas[3][2] == {"atividade": "estudo"}
    assert http.chamadas[1][0] == http.chamadas[3][0] == "PUT"


def test_login_recusado_nao_tenta_ler_e_nao_guarda_token():
    http = Roteiro((400, '{"error":{"message":"INVALID_LOGIN_CREDENTIALS"}}'), login_ok(), (200, "null"))
    c = cliente(http)
    with pytest.raises(ErroFirebase, match="login falhou: HTTP 400"):
        c.ultima_leitura()
    assert http.metodos() == ["POST"]
    assert c.ultima_leitura() is None            # na próxima tentativa faz login de novo
    assert http.metodos() == ["POST", "POST", "GET"]


def test_login_falhando_no_meio_do_retry_nao_deixa_token_velho():
    http = Roteiro(login_ok("T1"), (401, "{}"), (500, '{"error":"x"}'), login_ok("T2"), (200, "null"))
    c = cliente(http)
    with pytest.raises(ErroFirebase, match="login falhou"):
        c.ultima_leitura()
    assert c.ultima_leitura() is None
    assert http.consulta(4)["auth"] == ["T2"]


def test_erro_5xx_nao_repete():
    http = Roteiro(login_ok(), (503, '{"error":"Service unavailable"}'))
    with pytest.raises(ErroFirebase, match=r"HTTP 503 \(Service unavailable\)"):
        cliente(http).ultima_leitura()
    assert len(http.chamadas) == 2


def test_erro_de_rede_sobe_sem_a_url():
    http = Roteiro(login_ok(), ErroFirebase("sem conexão com o Firebase (confira a internet)"))
    with pytest.raises(ErroFirebase, match="sem conexão") as e:
        cliente(http).ultima_leitura()
    assert TOKEN not in str(e.value) and HOST not in str(e.value)


def test_resposta_que_nao_e_json_nao_vira_banco_vazio():
    http = Roteiro(login_ok(), (200, "<html>Bad gateway</html>"))
    with pytest.raises(ErroFirebase, match="não é JSON"):
        cliente(http).ultima_leitura()


# ======================================================================================
# ultima_leitura
# ======================================================================================
def test_ultima_leitura_pega_a_mais_nova_mesmo_fora_de_ordem():
    http = Roteiro(login_ok(), (200, banco_leituras(T0 + 120, T0, T0 + 60)))
    assert cliente(http).ultima_leitura().ts == T0 + 120


def test_ultima_leitura_campos():
    corpo = json.dumps({str(T0): leitura_json(T0, temp=28.5, umid=61.0, ldr=2300)})
    leitura = cliente(Roteiro(login_ok(), (200, corpo))).ultima_leitura()
    assert leitura == Leitura(T0, 28.5, 61.0, 2300)


def test_ultima_leitura_parametros_da_consulta():
    http = Roteiro(login_ok(), (200, "null"))
    cliente(http).ultima_leitura()
    q = http.consulta(1)
    assert urllib.parse.urlparse(http.chamadas[1][1]).path == "/leituras.json"
    assert q["orderBy"] == ['"$key"'] and q["limitToLast"] == [str(fr.ULTIMAS_N)] and q["auth"] == [TOKEN]
    assert http.chamadas[1][0] == "GET" and http.chamadas[1][2] is None


def test_banco_vazio_da_none():
    assert cliente(Roteiro(login_ok(), (200, "null"))).ultima_leitura() is None


def test_pula_leitura_invalida_no_topo():
    dados = {str(T0): leitura_json(T0), str(T0 + 60): leitura_json(T0 + 60, temp=999.0)}
    assert cliente(Roteiro(login_ok(), (200, json.dumps(dados)))).ultima_leitura().ts == T0


def test_tudo_invalido_da_none():
    dados = {str(T0): leitura_json(T0, umid=-5.0), "abc": {"x": 1}, str(T0 + 1): "texto"}
    assert cliente(Roteiro(login_ok(), (200, json.dumps(dados)))).ultima_leitura() is None


@pytest.mark.parametrize("corpo", ["[1, 2]", '"texto"', "42", "true"])
def test_formato_inesperado_levanta_erro(corpo):
    with pytest.raises(ErroFirebase, match="resposta inesperada"):
        cliente(Roteiro(login_ok(), (200, corpo))).ultima_leitura()


@pytest.mark.parametrize("quantas", [0, -1, 101, True, 2.5, "5", None])
def test_quantas_invalido(quantas):
    http = Roteiro()
    with pytest.raises(ValueError, match="quantas"):
        cliente(http).ultima_leitura(quantas)
    assert http.chamadas == []   # nem tenta login


# ======================================================================================
# avisos_recentes
# ======================================================================================
def banco_avisos(**itens):
    return json.dumps({str(k): v for k, v in itens.items()})


def test_avisos_ordenados_e_no_formato_do_estado():
    corpo = json.dumps({str(T0 + 30): {"atividade": "estudo"}, str(T0): {"atividade": "academia"}})
    http = Roteiro(login_ok(), (200, corpo))
    assert cliente(http).avisos_recentes(T0) == [(T0, "academia"), (T0 + 30, "estudo")]


def test_avisos_parametros_da_consulta():
    http = Roteiro(login_ok(), (200, "null"))
    cliente(http).avisos_recentes(T0 - 3600)
    q = http.consulta(1)
    assert urllib.parse.urlparse(http.chamadas[1][1]).path == "/atividades.json"
    assert q["orderBy"] == ['"$key"'] and q["startAt"] == [f'"{T0 - 3600}"'] and q["limitToLast"] == [str(fr.MAX_AVISOS)]


def test_avisos_vazio():
    assert cliente(Roteiro(login_ok(), (200, "null"))).avisos_recentes(T0) == []


def test_avisos_ignora_entradas_estragadas():
    ARABE = "".join(chr(0x660 + int(d)) for d in str(T0 + 8))
    assert int(ARABE) == T0 + 8 and ARABE.isdigit() and not ARABE.isascii()
    corpo = json.dumps({
        str(T0 + 1): {"atividade": "estudo"},                 # boa
        "abc": {"atividade": "estudo"},                       # chave não numérica
        "12": {"atividade": "estudo"},                        # ts absurdo (1970)
        str(T0 - 10): {"atividade": "estudo"},                # antes do corte desde_ts
        str(T0 + 2): "estudo",                                # valor não é objeto
        str(T0 + 3): {"atividade": 5},                        # nome não é texto
        str(T0 + 4): {"atividade": "Rm -rf /"},               # nome fora do padrão
        str(T0 + 5): {"atividade": ""},                       # nome vazio
        str(T0 + 6): {"outra": "coisa"},                      # sem o campo
        str(T0 + 7): {"atividade": "a" * 41},                 # nome longo demais
        ARABE: {"atividade": "estudo"},                       # dígitos não-ASCII que int() aceitaria como T0 + 8
    })
    assert cliente(Roteiro(login_ok(), (200, corpo))).avisos_recentes(T0) == [(T0 + 1, "estudo")]


def test_avisos_ts_absurdo_e_ignorado_mesmo_com_corte_zero():
    """Com desde_ts=0 só o limite TS_MINIMO (relógio do ESP32/servidor certo) separa o lixo do aviso real."""
    corpo = json.dumps({"12": {"atividade": "estudo"}, str(bf.TS_MINIMO - 1): {"atividade": "estudo"}, str(T0): {"atividade": "estudo"}})
    assert cliente(Roteiro(login_ok(), (200, corpo))).avisos_recentes(0) == [(T0, "estudo")]


def test_avisos_filtra_por_validas():
    corpo = json.dumps({str(T0): {"atividade": "estudo"}, str(T0 + 1): {"atividade": "antiga"}})
    http = Roteiro(login_ok(), (200, corpo))
    assert cliente(http).avisos_recentes(T0, validas=["estudo", "faculdade"]) == [(T0, "estudo")]


def test_avisos_sem_validas_aceita_qualquer_nome_bem_formado():
    corpo = json.dumps({str(T0): {"atividade": "antiga_2"}})
    assert cliente(Roteiro(login_ok(), (200, corpo))).avisos_recentes(T0) == [(T0, "antiga_2")]


def test_avisos_validas_aceita_gerador():
    corpo = json.dumps({str(T0): {"atividade": "estudo"}})
    assert cliente(Roteiro(login_ok(), (200, corpo))).avisos_recentes(T0, validas=(x for x in ["estudo"])) == [(T0, "estudo")]


@pytest.mark.parametrize("desde", [-1, 1.5, True, "1795500000", None])
def test_avisos_desde_invalido(desde):
    http = Roteiro()
    with pytest.raises(ValueError, match="desde_ts"):
        cliente(http).avisos_recentes(desde)
    assert http.chamadas == []


def test_avisos_formato_inesperado():
    with pytest.raises(ErroFirebase, match="resposta inesperada"):
        cliente(Roteiro(login_ok(), (200, "[1]"))).avisos_recentes(T0)


# ======================================================================================
# registrar_atividade
# ======================================================================================
def test_registrar_grava_com_o_relogio_do_servidor():
    rel = Relogio(T0 + 0.9)
    http = Roteiro(login_ok(), (200, '{"atividade":"academia"}'))
    ts = cliente(http, rel).registrar_atividade("academia", VALIDAS)
    assert ts == T0                                             # trunca a fração
    metodo, url, corpo = http.chamadas[1]
    assert metodo == "PUT" and corpo == {"atividade": "academia"}
    assert urllib.parse.urlparse(url).path == f"/atividades/{T0}.json"
    assert http.consulta(1)["auth"] == [TOKEN]


@pytest.mark.parametrize("nome", ["xyz", "", "ACADEMIA", None, 5, ["academia"], "academia "])
def test_registrar_recusa_nome_fora_da_lista_sem_chamar_a_rede(nome):
    http = Roteiro()
    with pytest.raises(ValueError, match="atividade desconhecida"):
        cliente(http).registrar_atividade(nome, VALIDAS)
    assert http.chamadas == []


def test_registrar_recusa_nome_mal_formado_mesmo_se_estiver_na_lista():
    http = Roteiro()
    with pytest.raises(ValueError):
        cliente(http).registrar_atividade("Rm -rf", ["Rm -rf"])
    assert http.chamadas == []


def test_registrar_aceita_atividade_da_rotina():
    http = Roteiro(login_ok(), (200, '{"atividade":"se_arrumar"}'))
    assert cliente(http).registrar_atividade("se_arrumar", [*VALIDAS, "se_arrumar"]) == T0


def test_registrar_mensagem_de_erro_corta_nome_enorme():
    with pytest.raises(ValueError) as e:
        cliente(Roteiro()).registrar_atividade("x" * 5000, VALIDAS)
    assert len(str(e.value)) < 120


def test_registrar_recusa_relogio_do_servidor_errado():
    http = Roteiro()
    with pytest.raises(ErroFirebase, match="relógio do servidor"):
        cliente(http, Relogio(0.0)).registrar_atividade("estudo", VALIDAS)
    assert http.chamadas == []


@pytest.mark.parametrize("eco", ["null", "{}", '{"atividade":"outra"}', '"academia"', "[1]"])
def test_registrar_exige_confirmacao_do_banco(eco):
    http = Roteiro(login_ok(), (200, eco))
    with pytest.raises(ErroFirebase, match="não confirmou"):
        cliente(http).registrar_atividade("academia", VALIDAS)


def test_registrar_com_permissao_negada():
    http = Roteiro(login_ok(), (401, '{"error":"Permission denied"}'), login_ok(), (401, '{"error":"Permission denied"}'))
    with pytest.raises(ErroFirebase, match=r"gravação falhou: HTTP 401 \(Permission denied\)"):
        cliente(http).registrar_atividade("academia", VALIDAS)


# ======================================================================================
# Segredos nunca aparecem nos erros
# ======================================================================================
@pytest.mark.parametrize("roteiro", [
    [(400, '{"error":{"message":"INVALID_PASSWORD"}}')],
    [login_ok(), (401, '{"error":"Permission denied"}'), login_ok(), (401, '{"error":"Permission denied"}')],
    [login_ok(), (500, "boom")],
    [login_ok(), (200, "não é json")],
    [login_ok(), (200, "[1]")],
    [(200, "{}")],                                    # login sem idToken
    [login_ok(), ErroFirebase("sem conexão com o Firebase (confira a internet)")],
])
def test_nenhum_erro_mostra_segredo(roteiro):
    http = Roteiro(*roteiro)
    with pytest.raises(ErroFirebase) as e:
        cliente(http).ultima_leitura()
    texto = str(e.value) + repr(e.value)
    for segredo in (*SEGREDOS, EMAIL):
        assert segredo not in texto


# ======================================================================================
# Com um banco que tem estado (fecha o ciclo gravar -> ler)
# ======================================================================================
def test_ciclo_gravar_e_ler_aviso():
    banco = FakeBanco()
    rel = Relogio()
    c = cliente(banco, rel)
    assert c.avisos_recentes(T0 - 3600) == []
    c.registrar_atividade("estudo", VALIDAS)
    rel.t += 60
    c.registrar_atividade("academia", VALIDAS)
    assert c.avisos_recentes(T0 - 3600) == [(T0, "estudo"), (T0 + 60, "academia")]
    assert c.avisos_recentes(T0 + 30) == [(T0 + 60, "academia")]
    assert banco.logins == 1


def test_dois_avisos_no_mesmo_segundo_ficam_com_o_ultimo():
    banco = FakeBanco()
    c = cliente(banco)
    c.registrar_atividade("estudo", VALIDAS)
    c.registrar_atividade("academia", VALIDAS)
    assert c.avisos_recentes(T0) == [(T0, "academia")]


def test_limite_de_avisos_devolve_os_mais_novos():
    banco = FakeBanco()
    for i in range(fr.MAX_AVISOS + 10):
        banco.atividades[str(T0 + i)] = {"atividade": "estudo"}
    avisos = cliente(banco).avisos_recentes(T0)
    assert len(avisos) == fr.MAX_AVISOS and avisos[-1][0] == T0 + fr.MAX_AVISOS + 9


def test_ultima_leitura_com_banco_de_verdade_falso():
    banco = FakeBanco()
    for i in range(20):
        banco.leituras[str(T0 + 60 * i)] = leitura_json(T0 + 60 * i, temp=20.0 + i)
    leitura = cliente(banco).ultima_leitura()
    assert leitura.ts == T0 + 60 * 19 and leitura.temp_c == 39.0


def test_do_firebase_ate_o_estado_do_servidor():
    """O caminho que o app.py vai seguir: avisos e leitura do banco entram direto no montar_estado."""
    rotina = ro.carregar_rotina({"blocos": [{"dias": "seg-sex", "inicio": "14:00", "fim": "18:00", "atividade": "faculdade"}]})
    agora = datetime(2026, 11, 23, 15, 30, tzinfo=ro.FUSO_LOCAL)
    t = int(agora.timestamp())
    banco = FakeBanco()
    banco.leituras[str(t - 20)] = leitura_json(t - 20, temp=27.44)
    rel = Relogio(float(t - 600))
    c = cliente(banco, rel)
    c.registrar_atividade("estudo", es.atividades_validas(rotina))
    rel.t = float(t)
    corte = t - int(rotina.aviso_validade_h * 3600)
    e = es.montar_estado(c.ultima_leitura(), rotina, c.avisos_recentes(corte, es.atividades_validas(rotina)), agora,
                         {"temperatura_c": {"limites": [26, 31]}, "umidade_pct": {"limites": [30, 60]}, "luz": {"limites": [1200, 2800]}})
    assert e["leitura"]["temp_c"] == 27.4 and e["leitura"]["ha_segundos"] == 20
    assert e["contexto"]["atividade"] == "estudo" and e["contexto"]["origem"] == "aviso"
    json.dumps(e, allow_nan=False)


# ======================================================================================
# Reforços (mutação automática): fronteiras de número e de tamanho
# ======================================================================================
def _logins(http):
    return sum("identitytoolkit" in url for _, url, _ in http.chamadas)


@pytest.mark.parametrize("passou_s,renova", [(2999, False), (3000, True), (3001, True)])
def test_token_e_renovado_com_exatos_50_minutos(passou_s, renova):
    rel = Relogio()
    http = Roteiro(login_ok(), (200, "null"), *([login_ok()] if renova else []), (200, "null"))
    c = cliente(http, rel)
    c.ultima_leitura()
    rel.t += passou_s
    c.ultima_leitura()
    assert _logins(http) == (2 if renova else 1)


def test_ultima_leitura_pede_as_5_ultimas_por_padrao():
    http = Roteiro(login_ok(), (200, "null"))
    cliente(http).ultima_leitura()
    assert http.consulta(1)["limitToLast"] == ["5"] and fr.ULTIMAS_N == 5


@pytest.mark.parametrize("quantas", [1, 100])
def test_quantas_aceita_os_extremos(quantas):
    http = Roteiro(login_ok(), (200, "null"))
    cliente(http).ultima_leitura(quantas)
    assert http.consulta(1)["limitToLast"] == [str(quantas)]


@pytest.mark.parametrize("quantas", [0, -1, 101, 1.5, True, "5", None])
def test_quantas_fora_do_intervalo_e_recusado(quantas):
    with pytest.raises(ValueError, match="quantas"):
        cliente(Roteiro()).ultima_leitura(quantas)


def test_avisos_pede_no_maximo_50_e_devolve_os_50_mais_novos():
    banco = FakeBanco()
    banco.atividades = {str(T0 + i): {"atividade": "estudo"} for i in range(60)}
    avisos = cliente(banco).avisos_recentes(0)
    assert fr.MAX_AVISOS == 50 and len(avisos) == 50
    assert avisos[0][0] == T0 + 10 and avisos[-1][0] == T0 + 59


def test_pedido_com_corpo_manda_content_type_e_pedido_sem_corpo_nao():
    vistos = []

    def http(metodo, url, corpo=None, cabecalhos=None):
        if "identitytoolkit" in url:
            return login_ok()
        vistos.append((metodo, corpo, cabecalhos))
        return (200, corpo.decode()) if metodo == "PUT" else (200, "null")

    c = cliente(http)
    c.avisos_recentes(0)
    c.registrar_atividade("estudo", VALIDAS)
    (m_get, corpo_get, cab_get), (m_put, corpo_put, cab_put) = vistos
    assert (m_get, corpo_get, cab_get) == ("GET", None, None)
    assert m_put == "PUT" and json.loads(corpo_put) == {"atividade": "estudo"}
    assert cab_put == {"Content-Type": "application/json"}


@pytest.mark.parametrize("nome,aceito", [("a", True), ("a" * 40, True), ("a" * 41, False), ("", False), ("a_b_9", True)])
def test_tamanho_do_nome_da_atividade(nome, aceito):
    banco = FakeBanco()
    c = cliente(banco)
    if aceito:
        assert c.registrar_atividade(nome, [nome]) == T0
        assert banco.atividades[str(T0)] == {"atividade": nome}
    else:
        with pytest.raises(ValueError):
            c.registrar_atividade(nome, [nome])
        assert banco.atividades == {}
    http = Roteiro(login_ok(), (200, json.dumps({str(T0): {"atividade": nome}})))
    assert cliente(http).avisos_recentes(0) == ([(T0, nome)] if aceito else [])


def test_mensagem_de_atividade_desconhecida_e_curta():
    with pytest.raises(ValueError) as e:
        cliente(Roteiro()).registrar_atividade("x" * 100, VALIDAS)
    assert "x" * 40 in str(e.value) and "x" * 41 not in str(e.value)


def test_aviso_exatamente_em_desde_ts_conta_e_o_anterior_nao():
    dados = {str(T0 - 1): {"atividade": "estudo"}, str(T0): {"atividade": "academia"}}
    http = Roteiro(login_ok(), (200, json.dumps(dados)))      # servidor que ignorou o startAt: o cliente filtra
    assert cliente(http).avisos_recentes(T0) == [(T0, "academia")]


def test_aviso_exatamente_no_ts_minimo_conta_e_o_anterior_nao():
    dados = {str(bf.TS_MINIMO - 1): {"atividade": "estudo"}, str(bf.TS_MINIMO): {"atividade": "academia"}}
    http = Roteiro(login_ok(), (200, json.dumps(dados)))
    assert cliente(http).avisos_recentes(0) == [(bf.TS_MINIMO, "academia")]


def test_relogio_do_servidor_exatamente_no_ts_minimo_ainda_grava():
    banco = FakeBanco()
    assert cliente(banco, Relogio(float(bf.TS_MINIMO))).registrar_atividade("estudo", VALIDAS) == bf.TS_MINIMO
    assert str(bf.TS_MINIMO) in banco.atividades


def test_relogio_do_servidor_um_segundo_antes_do_ts_minimo_recusa():
    banco = FakeBanco()
    with pytest.raises(ErroFirebase, match="relógio"):
        cliente(banco, Relogio(float(bf.TS_MINIMO - 1))).registrar_atividade("estudo", VALIDAS)
    assert banco.atividades == {}


# ======================================================================================
# Histórico para o painel
# ======================================================================================
def test_leituras_desde_parametros_e_ordem():
    http = Roteiro(login_ok(), (200, banco_leituras(T0 + 240, T0, T0 + 120)))
    leituras = cliente(http).leituras_desde(T0)
    assert [x.ts for x in leituras] == [T0, T0 + 120, T0 + 240]
    q = http.consulta(1)
    assert urllib.parse.urlparse(http.chamadas[1][1]).path == "/leituras.json"
    assert q["orderBy"] == ['"$key"'] and q["startAt"] == [f'"{T0}"'] and q["limitToLast"] == [str(fr.MAX_HISTORICO)]


def test_leituras_desde_vazio_e_descarta_estragadas_e_antigas():
    assert cliente(Roteiro(login_ok(), (200, "null"))).leituras_desde(T0) == []
    corpo = json.dumps({str(T0): leitura_json(T0), str(T0 + 1): {"ts": T0 + 1}, str(T0 - 5): leitura_json(T0 - 5)})
    assert [x.ts for x in cliente(Roteiro(login_ok(), (200, corpo))).leituras_desde(T0)] == [T0]


def test_leituras_desde_resposta_estranha_vira_erro_sem_segredo():
    with pytest.raises(ErroFirebase) as e:
        cliente(Roteiro(login_ok(), (200, "[1, 2]"))).leituras_desde(T0)
    assert not any(s in str(e.value) for s in SEGREDOS)


@pytest.mark.parametrize("desde, limite", [(-1, 10), (True, 10), ("1", 10), (T0, 0), (T0, fr.MAX_HISTORICO + 1), (T0, True)])
def test_leituras_desde_recusa_argumentos_ruins(desde, limite):
    with pytest.raises(ValueError):
        cliente(Roteiro()).leituras_desde(desde, limite)


def test_avisos_limite_maior_para_o_painel():
    http = Roteiro(login_ok(), (200, "null"))
    cliente(http).avisos_recentes(T0, limite=fr.MAX_AVISOS_PAINEL)
    assert http.consulta(1)["limitToLast"] == [str(fr.MAX_AVISOS_PAINEL)]
    with pytest.raises(ValueError):
        cliente(Roteiro()).avisos_recentes(T0, limite=fr.MAX_AVISOS_PAINEL + 1)
