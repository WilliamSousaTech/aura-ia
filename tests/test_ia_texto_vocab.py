"""Testes de ia/texto.py e ia/vocab.py."""
import pytest

from ia import contexto as c
from ia import texto as tx
from ia import vocab as vb


# ---------------------------------------------------------------- texto: lado da pessoa
@pytest.mark.parametrize("entrada, saida", [
    ("Tô com CALOR?", "to com calor"),
    ("  oi,   estou estudando agora!! ", "oi estou estudando agora"),
    ("Qual é a umidade?", "qual e a umidade"),
    ("açaí & café", "acai cafe"),
    ("", ""), (None, ""), (123, ""),
])
def test_normalizar_usuario(entrada, saida):
    assert tx.normalizar_usuario(entrada) == saida


def test_tokens_usuario_corta_no_maximo():
    palavras = " ".join(f"p{i}" for i in range(30))
    assert tx.tokens_usuario(palavras) == [f"p{i}" for i in range(tx.MAX_TOKENS_USUARIO)]
    assert tx.tokens_usuario(palavras, 3) == ["p0", "p1", "p2"]


# ---------------------------------------------------------------- texto: lado do modelo
def test_tokens_resposta_separa_pontuacao_e_mantem_marcadores():
    frase = "A umidade está em cerca de <umid> por cento, o ar está seco."
    assert tx.tokens_resposta(frase) == ["a", "umidade", "está", "em", "cerca", "de", "<umid>", "por", "cento", ",",
                                         "o", "ar", "está", "seco", "."]


def test_juntar_resposta_cola_pontuacao_e_poe_maiusculas():
    toks = ["entendi", ",", "você", "está", "estudando", ".", "o", "ar", "está", "seco", "!", "bons", "estudos", "."]
    assert tx.juntar_resposta(toks) == "Entendi, você está estudando. O ar está seco! Bons estudos."


def test_juntar_resposta_mantem_marcador_e_siglas():
    assert tx.juntar_resposta(["<umid>", "por", "cento", ".", "dht11", "e", "esp32"]) == "<umid> por cento. DHT11 e ESP32"


def test_juntar_resposta_vazia_e_so_pontuacao():
    assert tx.juntar_resposta([]) == ""
    assert tx.juntar_resposta([".", "oi"]) == ". Oi"


def test_ida_e_volta_preserva_o_texto_apos_normalizar_maiusculas():
    frase = "Agora o ar está seco, <umid> por cento. É bom beber água!"
    assert tx.juntar_resposta(tx.tokens_resposta(frase)) == frase


def test_palavra_com_hifen_continua_uma_so():
    assert tx.tokens_resposta("Ligado e com Wi-Fi.") == ["ligado", "e", "com", "wi-fi", "."]
    assert tx.juntar_resposta(["com", "wi-fi", "."]) == "Com Wi-Fi."


def test_substituir_marcadores():
    valores = {"<temp>": "29,4", "<umid>": "40,2"}
    assert tx.substituir_marcadores("Está <temp> graus e <umid> por cento.", valores) == "Está 29,4 graus e 40,2 por cento."
    assert tx.substituir_marcadores("sem marcador", {}) == "sem marcador"
