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
