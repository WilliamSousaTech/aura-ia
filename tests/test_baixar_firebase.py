"""Testes do download Firebase -> CSV. Nenhum deles usa internet: o HTTP é simulado."""
import json

import pytest

from coleta import baixar_firebase as bf
from coleta.baixar_firebase import ErroFirebase, Leitura

TS0 = 1_795_471_468   # uma leitura real do ESP32, 23/11/2026


def reg(ts, temp=27.5, umid=50.0, ldr=100):
    """Um registro como o ESP32 grava em /leituras/<ts>."""
    return {"ts": ts, "temp_c": temp, "umid_pct": umid, "ldr": ldr}


def dados(*tss):
    return {str(ts): reg(ts) for ts in tss}


class HttpFalso:
    """Devolve respostas prontas, na ordem, e guarda o que foi pedido."""

    def __init__(self, *respostas):
        self.respostas = list(respostas)
        self.chamadas = []

    def __call__(self, metodo, url, corpo=None, cabecalhos=None):
        self.chamadas.append((metodo, url, corpo))
        if not self.respostas and "/conversas.json" in url:
            return 200, "null"                # roteiros antigos não falam de conversas: banco sem nenhuma
        status, conteudo = self.respostas.pop(0)
        return status, conteudo if isinstance(conteudo, str) else json.dumps(conteudo)


# ---------- validação ----------
def test_parse_aceita_leituras_validas_e_ordena():
    leituras, rej = bf.parse_leituras(dados(TS0 + 60, TS0))
    assert [l.ts for l in leituras] == [TS0, TS0 + 60]
    assert leituras[0] == Leitura(TS0, 27.5, 50.0, 100)
    assert rej == {}


@pytest.mark.parametrize("vazio", [None, {}])
def test_parse_pasta_vazia(vazio):
    assert bf.parse_leituras(vazio) == ([], {})


def test_parse_formato_inesperado():
    assert bf.parse_leituras([1, 2]) == ([], {"formato": 1})
    assert bf.parse_leituras({"1795471468": 5}) == ([], {"formato": 1})


@pytest.mark.parametrize("registro,motivo", [
    ({"ts": TS0, "temp_c": 27.0, "umid_pct": 50.0}, "campo_ausente"),
    (reg(TS0, temp="27"), "tipo"),            # texto não vira número
    (reg(TS0, umid=True), "tipo"),            # bool é int em Python: tem que ser barrado
    (reg(TS0, ldr=100.5), "tipo"),            # ldr é inteiro
    (reg(TS0, temp=None), "tipo"),
    (reg(TS0, temp=85.0), "fora_de_faixa"),
    (reg(TS0, temp=-30.0), "fora_de_faixa"),
    (reg(TS0, umid=101.0), "fora_de_faixa"),
    (reg(TS0, ldr=4096), "fora_de_faixa"),
    (reg(TS0, ldr=-1), "fora_de_faixa"),
    (reg(1_000_000), "ts_invalido"),          # relógio do ESP32 ainda não tinha sincronizado
])
def test_parse_descarta_registros_invalidos(registro, motivo):
    chave = str(registro["ts"]) if isinstance(registro.get("ts"), int) else str(TS0)
    leituras, rej = bf.parse_leituras({chave: registro})
    assert leituras == []
    assert rej == {motivo: 1}


def test_parse_chave_diferente_do_ts_e_chave_nao_numerica():
    leituras, rej = bf.parse_leituras({str(TS0 + 1): reg(TS0), "teste": reg(TS0), "-5": reg(TS0), "12.5": reg(TS0)})
    assert leituras == []
    assert rej == {"ts_diferente_da_chave": 1, "chave_invalida": 3}


def test_parse_aceita_limites_exatos():
    leituras, rej = bf.parse_leituras({
        str(TS0): reg(TS0, temp=-20.0, umid=0.0, ldr=0),
        str(TS0 + 1): reg(TS0 + 1, temp=70.0, umid=100.0, ldr=4095),
    })
    assert len(leituras) == 2 and rej == {}


def test_parse_um_registro_ruim_nao_derruba_os_outros():
    entrada = dados(TS0, TS0 + 60)
    entrada[str(TS0 + 120)] = reg(TS0 + 120, temp=999)
    leituras, rej = bf.parse_leituras(entrada)
    assert [l.ts for l in leituras] == [TS0, TS0 + 60]
    assert rej == {"fora_de_faixa": 1}


# ---------- mesclar / buracos / fuso ----------
def test_mesclar_sem_duplicar_ordenado_e_mantendo_o_ja_salvo():
    antigo = Leitura(TS0, 27.0, 50.0, 10)
    mesmo_ts_valor_diferente = Leitura(TS0, 99.0, 99.0, 99)
    novo = Leitura(TS0 + 60, 28.0, 51.0, 20)
    resultado = bf.mesclar([antigo], [novo, mesmo_ts_valor_diferente])
    assert resultado == [antigo, novo]


def test_ultimo_ts():
    assert bf.ultimo_ts([]) is None
    assert bf.ultimo_ts([Leitura(5, 0, 0, 0), Leitura(9, 0, 0, 0)]) == 9


def test_ts_para_local_usa_utc_menos_3():
    assert bf.ts_para_local(1_700_000_000) == "2023-11-14 19:13:20"   # 22:13:20 UTC
    assert bf.ts_para_local(1_700_000_000 + 4 * 3600) == "2023-11-14 23:13:20"
    assert bf.ts_para_local(1_700_000_000 + 5 * 3600).startswith("2023-11-15 00:13")   # vira o dia


def test_buracos_so_acima_do_limite():
    l = lambda ts: Leitura(ts, 0, 0, 0)
    assert bf.encontrar_buracos([]) == []
    assert bf.encontrar_buracos([l(TS0)]) == []
    assert bf.encontrar_buracos([l(TS0), l(TS0 + 60), l(TS0 + 150)]) == []            # 90 s exatos não é buraco
    assert bf.encontrar_buracos([l(TS0 + 300), l(TS0), l(TS0 + 60)]) == [(TS0 + 60, TS0 + 300, 240)]   # aceita desordenado


# ---------- CSV ----------
def test_csv_ida_e_volta(tmp_path):
    caminho = str(tmp_path / "sub" / "leituras.csv")   # a pasta ainda não existe
    leituras = [Leitura(TS0 + 60, 27.55, 50.0, 4080), Leitura(TS0, 27.0, 51.5, 0)]
    bf.escrever_csv(caminho, leituras)
    lido = bf.ler_csv(caminho)
    assert [l.ts for l in lido] == [TS0, TS0 + 60]
    assert lido[0] == Leitura(TS0, 27.0, 51.5, 0)
    assert lido[1].ldr == 4080
    assert not (tmp_path / "sub" / "leituras.csv.tmp").exists()


def test_csv_tem_cabecalho_e_hora_local(tmp_path):
    caminho = str(tmp_path / "l.csv")
    bf.escrever_csv(caminho, [Leitura(1_700_000_000, 27.0, 50.0, 7)])
    linhas = (tmp_path / "l.csv").read_text(encoding="utf-8").splitlines()
    assert linhas[0] == "ts_utc,data_hora_local,temp_c,umid_pct,ldr"
    assert linhas[1] == "1700000000,2023-11-14 19:13:20,27.0,50.0,7"


def test_csv_inexistente_e_lista_vazia(tmp_path):
    assert bf.ler_csv(str(tmp_path / "nao_existe.csv")) == []


def test_csv_estragado_levanta_erro_com_a_linha(tmp_path):
    caminho = tmp_path / "ruim.csv"
    caminho.write_text("ts_utc,data_hora_local,temp_c,umid_pct,ldr\n1700000000,x,27.0,50.0,7\n1700000060,x,abc,50.0,7\n",
                       encoding="utf-8")
    with pytest.raises(ValueError, match="linha 3"):
        bf.ler_csv(str(caminho))


def test_csv_cabecalho_errado(tmp_path):
    caminho = tmp_path / "outro.csv"
    caminho.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cabeçalho"):
        bf.ler_csv(str(caminho))


# ---------- login ----------
def test_login_ok_devolve_token_e_usa_post_com_chave_codificada():
    http = HttpFalso((200, {"idToken": "TOKEN123", "expiresIn": "3600"}))
    assert bf.fazer_login("AIza chave/x", "a@b.com", "senha", http) == "TOKEN123"
    metodo, url, corpo = http.chamadas[0]
    assert metodo == "POST"
    assert url.endswith("?key=AIza%20chave%2Fx")
    assert json.loads(corpo) == {"email": "a@b.com", "password": "senha", "returnSecureToken": True}


def test_login_falho_mostra_o_motivo_sem_vazar_a_senha():
    http = HttpFalso((400, {"error": {"code": 400, "message": "INVALID_LOGIN_CREDENTIALS"}}))
    with pytest.raises(ErroFirebase) as e:
        bf.fazer_login("chave", "a@b.com", "SENHA_SECRETA", http)
    assert "INVALID_LOGIN_CREDENTIALS" in str(e.value) and "400" in str(e.value)
    assert "SENHA_SECRETA" not in str(e.value)


def test_login_sem_idtoken_ou_resposta_nao_json():
    with pytest.raises(ErroFirebase, match="sem idToken"):
        bf.fazer_login("k", "e", "s", HttpFalso((200, {"expiresIn": "3600"})))
    with pytest.raises(ErroFirebase, match="sem idToken"):
        bf.fazer_login("k", "e", "s", HttpFalso((200, "<html>")))
    with pytest.raises(ErroFirebase, match="HTTP 500"):
        bf.fazer_login("k", "e", "s", HttpFalso((500, "<html>")))


# ---------- download ----------
def test_url_usa_chave_codificada_e_o_filtro_incremental():
    url = bf._url_leituras("https://meu-host.firebaseio.com/", "TOK", 1795471529, 5000)
    assert url.startswith("https://meu-host.firebaseio.com/leituras.json?")
    assert "orderBy=%22%24key%22" in url
    assert "startAt=%221795471529%22" in url
    assert "limitToFirst=5000" in url
    assert "auth=TOK" in url


def test_baixar_pasta_vazia_devolve_nada():
    http = HttpFalso((200, "null"))
    assert bf.baixar_leituras("h", "t", None, http) == ([], {})
    assert len(http.chamadas) == 1


def test_baixar_incremental_pede_a_partir_do_ts_seguinte():
    http = HttpFalso((200, dados(TS0 + 60, TS0 + 120)))
    leituras, rej = bf.baixar_leituras("h", "t", TS0, http, pagina=5000)
    assert [l.ts for l in leituras] == [TS0 + 60, TS0 + 120]
    assert f"startAt=%22{TS0 + 1}%22" in http.chamadas[0][1]
    assert len(http.chamadas) == 1   # página incompleta: não pede outra


def test_baixar_pagina_cheia_continua_ate_acabar():
    http = HttpFalso(
        (200, dados(TS0, TS0 + 60)),            # página cheia (pagina=2): continua
        (200, dados(TS0 + 120, TS0 + 180)),     # cheia de novo
        (200, dados(TS0 + 240)),                # incompleta: acaba
    )
    leituras, _ = bf.baixar_leituras("h", "t", None, http, pagina=2)
    assert [l.ts for l in leituras] == [TS0 + 60 * i for i in range(5)]
    assert len(http.chamadas) == 3
    assert f"startAt=%22{TS0 + 61}%22" in http.chamadas[1][1]
    assert f"startAt=%22{TS0 + 181}%22" in http.chamadas[2][1]


def test_baixar_nao_entra_em_laco_quando_so_vem_chave_invalida():
    http = HttpFalso((200, {"teste": reg(TS0), "outra": reg(TS0)}))   # página cheia (2), mas sem chave numérica
    leituras, rej = bf.baixar_leituras("h", "t", None, http, pagina=2)
    assert leituras == [] and rej == {"chave_invalida": 2}
    assert len(http.chamadas) == 1


def test_baixar_acumula_motivos_de_descarte_entre_paginas():
    pagina1 = dados(TS0)
    pagina1[str(TS0 + 1)] = reg(TS0 + 1, temp=500)
    http = HttpFalso((200, pagina1), (200, {str(TS0 + 60): reg(TS0 + 60, umid=-5)}))
    leituras, rej = bf.baixar_leituras("h", "t", None, http, pagina=2)
    assert [l.ts for l in leituras] == [TS0]
    assert rej == {"fora_de_faixa": 2}


def test_baixar_erro_401_nao_vaza_o_token():
    http = HttpFalso((401, {"error": "Permission denied"}))
    with pytest.raises(ErroFirebase) as e:
        bf.baixar_leituras("h", "TOKEN_SECRETO", None, http)
    assert "401" in str(e.value) and "Permission denied" in str(e.value)
    assert "TOKEN_SECRETO" not in str(e.value)


def test_baixar_resposta_nao_dicionario_e_erro():
    with pytest.raises(ErroFirebase, match="inesperada"):
        bf.baixar_leituras("h", "t", None, HttpFalso((200, "[1,2,3]")))


# ---------- linha de comando (ponta a ponta, sem internet) ----------
def _ambiente(monkeypatch):
    monkeypatch.setenv("FIREBASE_API_KEY", "chave")
    monkeypatch.setenv("FIREBASE_EMAIL", "esp32@teste.com")
    monkeypatch.setenv("FIREBASE_SENHA", "senha")


def test_principal_baixa_incrementalmente_e_sinaliza_buraco(tmp_path, monkeypatch, capsys):
    _ambiente(monkeypatch)
    saida = str(tmp_path / "l.csv")
    rel = ["--saida-atividades", str(tmp_path / "a.csv")]
    # 1ª execução: 3 leituras, com um buraco de 4 min entre a 2ª e a 3ª
    http1 = HttpFalso((200, {"idToken": "T"}), (200, dados(TS0, TS0 + 60, TS0 + 300)), (200, "null"))
    assert bf.principal(["--saida", saida] + rel, http1) == 0
    texto = capsys.readouterr().out
    assert "Novas leituras salvas: 3" in texto and "Buracos de tempo" in texto and "4 min 0 s" in texto
    assert len(bf.ler_csv(saida)) == 3

    # 2ª execução: só pede o que veio depois de TS0+300 e acrescenta
    http2 = HttpFalso((200, {"idToken": "T"}), (200, dados(TS0 + 360)), (200, "null"))
    assert bf.principal(["--saida", saida] + rel, http2) == 0
    assert f"startAt=%22{TS0 + 301}%22" in http2.chamadas[1][1]
    assert [l.ts for l in bf.ler_csv(saida)] == [TS0, TS0 + 60, TS0 + 300, TS0 + 360]


def test_principal_completo_reabaixa_e_nao_duplica(tmp_path, monkeypatch):
    _ambiente(monkeypatch)
    saida = str(tmp_path / "l.csv")
    bf.escrever_csv(saida, [Leitura(TS0, 27.0, 50.0, 1)])
    http = HttpFalso((200, {"idToken": "T"}), (200, dados(TS0, TS0 + 60)), (200, "null"))
    assert bf.principal(["--saida", saida, "--completo", "--saida-atividades", str(tmp_path / "a.csv")], http) == 0
    assert f"startAt=%220%22" in http.chamadas[1][1]
    lidas = bf.ler_csv(saida)
    assert [l.ts for l in lidas] == [TS0, TS0 + 60]
    assert lidas[0].ldr == 1   # o dado já salvo não foi reescrito


def test_principal_login_falho_devolve_1_e_nao_mexe_no_csv(tmp_path, monkeypatch, capsys):
    _ambiente(monkeypatch)
    monkeypatch.setenv("FIREBASE_SENHA", "SENHA_SECRETA_XYZ")
    saida = str(tmp_path / "l.csv")
    http = HttpFalso((400, {"error": {"message": "INVALID_LOGIN_CREDENTIALS"}}))
    assert bf.principal(["--saida", saida, "--saida-atividades", str(tmp_path / "a.csv")], http) == 1
    saida_terminal = capsys.readouterr()
    assert "INVALID_LOGIN_CREDENTIALS" in saida_terminal.err
    assert "SENHA_SECRETA_XYZ" not in saida_terminal.err + saida_terminal.out
    assert not (tmp_path / "l.csv").exists()


def test_principal_csv_estragado_aborta_sem_baixar(tmp_path, monkeypatch):
    _ambiente(monkeypatch)
    ruim = tmp_path / "l.csv"
    ruim.write_text("a,b\n1,2\n", encoding="utf-8")
    http = HttpFalso()   # qualquer chamada de rede estouraria (lista vazia)
    assert bf.principal(["--saida", str(ruim), "--saida-atividades", str(tmp_path / "a.csv")], http) == 1
    assert http.chamadas == []
    assert ruim.read_text(encoding="utf-8") == "a,b\n1,2\n"


# ---------- relatos de atividade ----------
def aviso(ts, nome="estudo"):
    return str(ts), {"atividade": nome}


def test_parse_atividades_ordena_e_aceita_nomes_validos():
    d = dict([aviso(TS0 + 60, "academia"), aviso(TS0, "estudo"), aviso(TS0 + 5, "se_arrumar")])
    avisos, descartados = bf.parse_atividades(d)
    assert avisos == [(TS0, "estudo"), (TS0 + 5, "se_arrumar"), (TS0 + 60, "academia")] and descartados == 0


@pytest.mark.parametrize("chave, valor", [
    ("abc", {"atividade": "estudo"}),                       # chave não numérica
    ("12345", {"atividade": "estudo"}),                     # ts de relógio errado
    (str(TS0), {"atividade": "Estudo"}),                    # maiúscula
    (str(TS0), {"atividade": "estudo agora"}),              # espaço
    (str(TS0), {"atividade": ""}),
    (str(TS0), {"atividade": "x" * 41}),
    (str(TS0), {"atividade": 7}),
    (str(TS0), {"outro": "estudo"}),
    (str(TS0), "estudo"),
    (str(TS0), None),
])
def test_parse_atividades_descarta_so_o_ruim(chave, valor):
    d = dict([aviso(TS0 + 1, "faculdade")])
    d[chave] = valor
    avisos, descartados = bf.parse_atividades(d)
    assert avisos == [(TS0 + 1, "faculdade")] and descartados == 1


@pytest.mark.parametrize("vazio", [None, {}])
def test_parse_atividades_pasta_vazia(vazio):
    assert bf.parse_atividades(vazio) == ([], 0)


def test_parse_atividades_formato_inesperado():
    with pytest.raises(ErroFirebase):
        bf.parse_atividades(["estudo"])


def test_mesclar_atividades_sem_duplicar_e_mantendo_o_salvo():
    salvos = [(TS0, "estudo")]
    novos = [(TS0, "academia"), (TS0 + 9, "jantar_dormir")]
    assert bf.mesclar_atividades(salvos, novos) == [(TS0, "estudo"), (TS0 + 9, "jantar_dormir")]


def test_csv_de_atividades_ida_e_volta_ordenado(tmp_path):
    caminho = str(tmp_path / "pasta" / "a.csv")
    bf.escrever_csv_atividades(caminho, [(TS0 + 5, "estudo"), (TS0, "academia")])
    assert bf.ler_csv_atividades(caminho) == [(TS0, "academia"), (TS0 + 5, "estudo")]
    assert not (tmp_path / "pasta" / "a.csv.tmp").exists()


def test_csv_de_atividades_inexistente_cabecalho_errado_e_linha_ruim(tmp_path):
    assert bf.ler_csv_atividades(str(tmp_path / "nao_existe.csv")) == []
    errado = tmp_path / "e.csv"
    errado.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cabeçalho"):
        bf.ler_csv_atividades(str(errado))
    ruim = tmp_path / "r.csv"
    ruim.write_text(f"ts_utc,atividade\n{TS0},estudo\n{TS0 + 1},Nome Errado\n", encoding="utf-8")
    with pytest.raises(ValueError, match="linha 3"):
        bf.ler_csv_atividades(str(ruim))


def test_csv_de_atividades_e_lido_pelo_gerador_do_corpus(tmp_path):
    """O contrato entre o baixador e o treino: as mesmas duas colunas."""
    from ia.gerador_corpus import ler_relatos_csv
    caminho = str(tmp_path / "a.csv")
    bf.escrever_csv_atividades(caminho, [(TS0, "estudo"), (TS0 + 5, "nao_existe_na_rotina")])
    assert ler_relatos_csv(caminho, ["estudo", "academia"]) == [(TS0, "estudo")]


def test_baixar_atividades_pede_tudo_com_a_chave_codificada():
    http = HttpFalso((200, dict([aviso(TS0)])))
    avisos, descartados = bf.baixar_atividades("meu-banco.firebaseio.com/", "T/K?", http)
    metodo, url, _ = http.chamadas[0]
    assert metodo == "GET" and url == "https://meu-banco.firebaseio.com/atividades.json?auth=T%2FK%3F"
    assert avisos == [(TS0, "estudo")] and descartados == 0


def test_baixar_atividades_erro_nao_vaza_o_token():
    http = HttpFalso((401, {"error": "Permission denied"}))
    with pytest.raises(ErroFirebase) as e:
        bf.baixar_atividades("h.firebaseio.com", "TOKEN_SECRETO", http)
    assert "Permission denied" in str(e.value) and "TOKEN_SECRETO" not in str(e.value)


def test_principal_baixa_os_relatos_e_mescla_na_segunda_vez(tmp_path, monkeypatch, capsys):
    _ambiente(monkeypatch)
    saida, rel = str(tmp_path / "l.csv"), str(tmp_path / "a.csv")
    http1 = HttpFalso((200, {"idToken": "T"}), (200, dados(TS0)), (200, dict([aviso(TS0 + 10, "estudo")])))
    assert bf.principal(["--saida", saida, "--saida-atividades", rel], http1) == 0
    assert "Relatos de atividade: 1 no total (1 novos)" in capsys.readouterr().out
    http2 = HttpFalso((200, {"idToken": "T"}), (200, dados(TS0 + 60)),
                      (200, dict([aviso(TS0 + 10, "estudo"), aviso(TS0 + 20, "academia"), ("lixo", {})])))
    assert bf.principal(["--saida", saida, "--saida-atividades", rel], http2) == 0
    texto = capsys.readouterr().out
    assert "2 no total (1 novos, 1 descartados)" in texto
    assert bf.ler_csv_atividades(rel) == [(TS0 + 10, "estudo"), (TS0 + 20, "academia")]


def test_principal_falha_nos_relatos_nao_perde_as_leituras(tmp_path, monkeypatch, capsys):
    _ambiente(monkeypatch)
    saida, rel = str(tmp_path / "l.csv"), tmp_path / "a.csv"
    http = HttpFalso((200, {"idToken": "T"}), (200, dados(TS0)), (401, {"error": "Permission denied"}))
    assert bf.principal(["--saida", saida, "--saida-atividades", str(rel)], http) == 0
    erro = capsys.readouterr().err
    assert "AVISO" in erro and "Permission denied" in erro
    assert len(bf.ler_csv(saida)) == 1 and not rel.exists()


def test_principal_csv_de_atividades_estragado_aborta_sem_baixar(tmp_path, monkeypatch):
    _ambiente(monkeypatch)
    ruim = tmp_path / "a.csv"
    ruim.write_text("a,b\n1,2\n", encoding="utf-8")
    http = HttpFalso()
    assert bf.principal(["--saida", str(tmp_path / "l.csv"), "--saida-atividades", str(ruim)], http) == 1
    assert http.chamadas == [] and ruim.read_text(encoding="utf-8") == "a,b\n1,2\n"


# ---------- camada urllib real (contra um servidor local, ainda sem internet) ----------
@pytest.fixture
def servidor_local():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/ok"):
                corpo, status = b'{"a": 1}', 200
            else:
                corpo, status = b'{"error": "Permission denied"}', 401
            self.send_response(status)
            self.send_header("Content-Length", str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)

        def log_message(self, *args):   # sem ruído no terminal do pytest
            pass

    servidor = HTTPServer(("127.0.0.1", 0), Handler)
    fio = threading.Thread(target=servidor.serve_forever, daemon=True)
    fio.start()
    yield f"http://127.0.0.1:{servidor.server_port}"
    servidor.shutdown()
    servidor.server_close()


def test_urllib_devolve_status_e_corpo_em_200_e_em_401(servidor_local):
    assert bf._http_urllib("GET", servidor_local + "/ok") == (200, '{"a": 1}')
    status, texto = bf._http_urllib("GET", servidor_local + "/negado?auth=TOKEN_SECRETO")
    assert status == 401 and "Permission denied" in texto


def test_urllib_sem_conexao_vira_erro_sem_vazar_a_url():
    with pytest.raises(ErroFirebase) as e:
        bf._http_urllib("GET", "http://127.0.0.1:1/x?auth=TOKEN_SECRETO", timeout=2)
    assert "TOKEN_SECRETO" not in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__


# ---------- brechas encontradas por mutação ----------
def test_baixar_servidor_que_ignora_o_startat_nao_gera_laco_infinito():
    class SempreAMesmaPagina:
        def __init__(self):
            self.chamadas = 0

        def __call__(self, metodo, url, corpo=None, cabecalhos=None):
            self.chamadas += 1
            assert self.chamadas < 10, "laço infinito: a trava de segurança não funcionou"
            return 200, json.dumps(dados(TS0, TS0 + 60))   # cheia (pagina=2) e sempre igual

    http = SempreAMesmaPagina()
    leituras, _ = bf.baixar_leituras("h", "t", None, http, pagina=2)
    assert http.chamadas == 2
    assert {l.ts for l in leituras} == {TS0, TS0 + 60}   # repetidas, mas mesclar() tira a duplicata depois


def test_csv_e_gravado_em_ordem_de_tempo(tmp_path):
    caminho = tmp_path / "l.csv"
    bf.escrever_csv(str(caminho), [Leitura(TS0 + 120, 1.0, 1.0, 1), Leitura(TS0, 1.0, 1.0, 1), Leitura(TS0 + 60, 1.0, 1.0, 1)])
    tss = [int(linha.split(",")[0]) for linha in caminho.read_text(encoding="utf-8").splitlines()[1:]]
    assert tss == [TS0, TS0 + 60, TS0 + 120]



def test_baixar_conversas_so_guarda_as_que_tem_fala_e_ficha():
    http = HttpFalso((200, {"-b": {"fala": "oi", "ficha": ["f_rep"], "tipo": "eventos"}, "-a": {"fala": 3},
                            "-c": "lixo"}))
    assert bf.baixar_conversas("x.firebaseio.com", "T", http) == [{"fala": "oi", "ficha": ["f_rep"], "tipo": "eventos"}]
    with pytest.raises(bf.ErroFirebase):
        bf.baixar_conversas("x.firebaseio.com", "T", HttpFalso((403, {"error": "Permission denied"})))
