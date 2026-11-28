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
