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


def test_substituir_marcador_sem_valor_levanta():
    with pytest.raises(KeyError):
        tx.substituir_marcadores("Está <umid> por cento.", {"<temp>": "29,4"})
    assert tx.marcadores_sem_valor("<temp> e <umid>", {"<temp>": "1"}) == ["<umid>"]


def test_valor_nao_e_reinterpretado_como_marcador():
    # um valor que "parece" marcador não pode causar nova troca nem erro
    assert tx.substituir_marcadores("<temp>", {"<temp>": "<umid>"}) == "<umid>"


# ---------------------------------------------------------------- vocabulário
def _vocab():
    return vb.construir_vocabulario(["faculdade", "estudo"], ["oi", "umidade"], ["está", "seco", "."])


def test_vocabulario_tem_tokens_fixos_na_ordem_prevista():
    v = _vocab()
    assert v.itos[:len(vb.ESPECIAIS)] == list(vb.ESPECIAIS)
    for t in c.TOKENS_CONTEXTO + c.INTENCAO_TOKENS + c.MARCADORES + ("a_livre", "a_faculdade", "a_estudo"):
        assert t in v.stoi
    assert v.itos.index("a_estudo") < v.itos.index("a_faculdade") < v.itos.index("a_livre")


def test_palavras_ordenadas_e_sem_duplicar_fixos():
    v = vb.construir_vocabulario([], ["zebra", "oi", "i_relato", "s_ok"], ["abc"])
    palavras = v.itos[len(v.itos) - 3:]
    assert palavras == ["abc", "oi", "zebra"]
    assert v.itos.count("i_relato") == 1


def test_codificar_desconhecido_vira_unk_e_ids_de_e_estrito():
    v = _vocab()
    assert v.codificar(["oi", "nuncavisto"]) == [v.id("oi"), v.unk]
    with pytest.raises(KeyError):
        v.ids_de(["nuncavisto"])
    assert v.decodificar(v.codificar(["oi", "seco"])) == ["oi", "seco"]


def test_vocabulario_deterministico():
    assert _vocab().itos == _vocab().itos


def test_salvar_e_carregar(tmp_path):
    v = _vocab()
    v.salvar(tmp_path / "x" / "vocab.json")
    assert vb.Vocabulario.carregar(tmp_path / "x" / "vocab.json").itos == v.itos


@pytest.mark.parametrize("conteudo", ['{"versao": 9, "tokens": []}', "[]", '{"versao": 1}', '{"versao": 1, "tokens": "a"}'])
def test_carregar_formato_invalido(tmp_path, conteudo):
    (tmp_path / "v.json").write_text(conteudo, encoding="utf-8")
    with pytest.raises(ValueError):
        vb.Vocabulario.carregar(tmp_path / "v.json")


def test_vocabulario_recusa_repetidos_e_sem_especiais():
    with pytest.raises(ValueError):
        vb.Vocabulario(list(vb.ESPECIAIS) + ["a", "a"])
    with pytest.raises(ValueError):
        vb.Vocabulario(["a", "b"])


def test_nomes_proprios_voltam_com_maiuscula():
    from ia import texto as tx
    t = tx.juntar_resposta(tx.tokens_resposta("Eu sou a Aura. Para isso, vale pesquisar no Google."))
    assert t == "Eu sou a Aura. Para isso, vale pesquisar no Google."
