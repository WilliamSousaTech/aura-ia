import csv
import random
from datetime import datetime

import pytest

from coleta import coletor
from coleta.protocolo import ProtocoloInvalido, parse_linha
from coleta.regras import categorias, categorizar, sugerir_resposta

CFG = {
    "temperatura_c": {"limites": [26, 31]},
    "umidade_pct": {"limites": [30, 60]},
    "luz": {"invertido": False, "limites": [1200, 2800]},
    "semente_sugestoes": 42,
}


# ---------- protocolo ----------
def test_ignora_comentarios_e_ruido():
    assert parse_linha("# coletor pronto") is None
    assert parse_linha("ets Jun  8 2016 00:22:57") is None
    assert parse_linha("") is None


def test_parse_telemetria_valida():
    l = parse_linha("D,2000,31.0,40.0,2650,2048,3,0")
    assert (l.tipo, l.temp_c, l.umid_pct, l.ldr_raw, l.pot_raw, l.nivel, l.ir_obstaculo) == ("D", 31.0, 40.0, 2650, 2048, 3, 0)
    assert l.dht_ok


def test_nan_do_dht_vira_none():
    l = parse_linha("B,5000,nan,nan,100,4095,5,1")
    assert l.temp_c is None and l.umid_pct is None and not l.dht_ok


@pytest.mark.parametrize("linha", [
    "D,1,2,3",                    # campos faltando
    "D,1,30.0,40.0,5000,0,3,0",   # ADC fora de faixa
    "D,1,30.0,40.0,100,0,9,0",    # nivel fora de faixa
    "D,1,30.0,40.0,100,0,3,2",    # ir invalido
    "D,x,30.0,40.0,100,0,3,0",    # numero invalido
])
def test_linhas_malformadas_levantam_erro(linha):
    with pytest.raises(ProtocoloInvalido):
        parse_linha(linha)


# ---------- regras ----------
def test_bordas_das_categorias():
    nomes = ("a", "b", "c")
    assert categorizar(25.9, [26, 31], nomes) == "a"
    assert categorizar(26, [26, 31], nomes) == "b"
    assert categorizar(31, [26, 31], nomes) == "c"


def test_limites_invalidos():
    with pytest.raises(ValueError):
        categorizar(1, [5, 5], ("a", "b", "c"))


def test_luz_invertida():
    cfg = {**CFG, "luz": {"invertido": True, "limites": [1200, 2800]}}
    assert categorias(30, 40, 4000, cfg)[2] == "baixa"   # muito escuro no módulo invertido
    assert categorias(30, 40, 4000, CFG)[2] == "alta"


def test_sugestao_reprodutivel_e_com_tom_por_nivel():
    a = sugerir_resposta("quente", "seca", "alta", 4, random.Random(1))
    b = sugerir_resposta("quente", "seca", "alta", 4, random.Random(1))
    assert a == b and a.startswith("Atenção:") and "ventilar" in a
    assert "bem" in sugerir_resposta("amena", "confortavel", "media", 1, random.Random(1)).lower()
    assert sugerir_resposta("amena", "confortavel", "media", 3, random.Random(1)).endswith("Vale acompanhar.")


# ---------- CSV ----------
def test_csv_cabecalho_uma_vez_e_ids_sequenciais(tmp_path):
    caminho = tmp_path / "x.csv"
    assert coletor.proximo_id(caminho) == 1
    l = parse_linha("B,1,31.0,40.0,2650,2048,3,0")
    for i in (1, 2):
        coletor.anexar_csv(caminho, coletor.montar_registro(l, i, CFG, "Pergunta, com vírgula?", "ok", "manual", "t"))
    assert coletor.proximo_id(caminho) == 3
    linhas = list(csv.DictReader(open(caminho, encoding="utf-8")))
    assert [r["id"] for r in linhas] == ["1", "2"] and linhas[0]["pergunta"] == "Pergunta, com vírgula?"
    assert list(linhas[0].keys()) == coletor.CSV_COLUNAS


# ---------- loop com serial falsa ----------
class SerialFalsa:
    def __init__(self, linhas):
        self._linhas = [l.encode() + b"\n" for l in linhas]
        self.escritos = []

    def readline(self):
        if not self._linhas:
            raise KeyboardInterrupt
        return self._linhas.pop(0)

    def write(self, dados):
        self.escritos.append(dados)

    def reset_input_buffer(self):
        pass


def test_loop_salva_descarta_e_rejeita_dht_nan(tmp_path):
    caminho = tmp_path / "d.csv"
    ser = SerialFalsa([
        "# pronto", "lixo de boot", "D,2000,31.0,40.0,2650,2048,3,0",
        "B,3000,31.0,40.0,2650,2048,3,0",   # salva com sugestão
        "B,4000,nan,nan,2650,2048,3,0",     # DHT falhou: NAK
        "B,5000,27.0,50.0,2000,1000,2,0",   # descartada com x
        "B,6000,33.0,25.0,3500,4000,5,1",   # resposta manual
    ])
    # ordem dos inputs: B1 (pergunta, resposta) | B3 (pergunta, resposta=x) | B4 (pergunta, resposta)
    respostas = iter(["", "", "", "x", "Qual a temperatura?", "Muito quente e seco, ligue o ventilador."])
    saidas = []
    n = coletor.rodar(ser, caminho, CFG, entrada=lambda _: next(respostas),
                      saida=lambda m, **kw: saidas.append(m), agora=lambda: datetime(2026, 11, 23, 14, 0, 0))
    assert n == 2
    linhas = list(csv.DictReader(open(caminho, encoding="utf-8")))
    assert [r["id"] for r in linhas] == ["1", "2"]
    assert linhas[0]["fonte_resposta"] == "sugestao" and linhas[0]["pergunta"] == coletor.PERGUNTA_PADRAO
    assert linhas[1]["fonte_resposta"] == "manual" and linhas[1]["temp_cat"] == "muito_quente"
    assert ser.escritos == [b"ACK,1\n", b"NAK,dht\n", b"NAK,descartado\n", b"ACK,2\n"]
    assert linhas[0]["timestamp"] == "2026-11-23T14:00:00"
