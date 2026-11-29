"""Testes de ia/gerar.py com um "modelo" de mentira que segue um roteiro (sem PyTorch)."""
import numpy as np
import pytest

from ia import contexto as c
from ia import sequencia as sq
from ia.gerar import Gerador
from ia.vocab import construir_vocabulario

VOCAB = construir_vocabulario(["estudo", "faculdade"], ["oi", "umidade"], ["a", "umidade", "está", "seco", ".", "ok"])
CTX = ("d_qua", "h10", "s_ok", "t_amena", "u_seca", "l_media")


def roteiro(falas, preferido=None, ruido=0.0):
    """logits_fn que, a cada passo, dá nota alta ao próximo token do roteiro e `ruido` aos demais."""
    def fn(ids):
        notas = np.full(len(VOCAB), -5.0)
        passo = len(ids)
        if passo in falas:
            notas[VOCAB.id(falas[passo])] = 10.0
        if preferido:
            notas[VOCAB.id(preferido)] = 20.0       # tenta "furar" as travas
        return notas + ruido
    return fn


def _falas(intencao, atividade, palavras, tam_prompt=10):
    """Roteiro completo para um prompt com `tam_prompt` tokens (<bos> + 6 + <usuario> + 1 palavra + <intencao> = 10)."""
    f = {tam_prompt: f"i_{intencao}", tam_prompt + 2: f"a_{atividade}", tam_prompt + 4: "<resposta>"}
    pos = tam_prompt + 5                            # <atividade> a_x <ficha> <resposta> e então as palavras
    for p in palavras:
        f[pos] = p
        pos += 1
    f[pos] = "<eos>"
    return f


def test_gera_intencao_atividade_e_resposta():
    fn = roteiro(_falas("umidade", "estudo", ["a", "umidade", "<umid>", "está", "seco", "."]))
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], {"<umid>"}, temperatura=0)
    assert (g.intencao, g.atividade) == ("umidade", "estudo")
    assert g.resposta == ("a", "umidade", "<umid>", "está", "seco", ".") and g.terminou
    assert 0.0 < g.prob_intencao <= 1.0 and 0.0 < g.prob_atividade <= 1.0


def test_probabilidades_somam_so_entre_as_opcoes_validas():
    fn = roteiro(_falas("umidade", "estudo", ["ok"]), preferido="seco")      # "seco" tem a nota mais alta de todas
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=0)
    assert g.intencao in c.INTENCOES and g.atividade in ("estudo", "faculdade", "livre")


def test_intencao_e_atividade_so_saem_dos_tokens_certos():
    fn = roteiro({}, preferido="oi")
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=0)
    assert g.intencao in c.INTENCOES and g.atividade in ("estudo", "faculdade", "livre")


def test_marcador_sem_valor_nunca_sai_mesmo_se_o_modelo_quiser():
    fn = roteiro(_falas("umidade", "estudo", ["<umid>", "<temp>", "ok"]))
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], valores_disponiveis=(), temperatura=0)
    assert "<umid>" not in g.resposta and "<temp>" not in g.resposta


def test_marcador_com_valor_pode_sair_e_so_o_que_tem_valor():
    fn = roteiro(_falas("umidade", "estudo", ["<umid>", "<temp>", "ok"]))
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], valores_disponiveis={"<umid>"}, temperatura=0)
    assert "<umid>" in g.resposta and "<temp>" not in g.resposta


def test_sem_a_trava_o_marcador_passa_para_medirmos_o_que_o_modelo_aprendeu():
    fn = roteiro(_falas("umidade", "estudo", ["<umid>"]))
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=0, proibir_marcadores_sem_valor=False)
    assert g.resposta == ("<umid>",)


def test_tokens_estruturais_nunca_saem_na_resposta():
    fn = roteiro({}, preferido="d_qua")
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=0, max_resposta=5)
    assert all(t not in c.TOKENS_CONTEXTO and not t.startswith(("a_", "i_", "<")) for t in g.resposta)


def test_corta_no_maximo_e_marca_que_nao_terminou():
    fn = roteiro({}, preferido="ok")
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=0, max_resposta=7)
    assert len(g.resposta) == 7 and not g.terminou


def test_eos_imediato_da_resposta_vazia():
    fn = roteiro(_falas("rotina", "livre", []))
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=0)
    assert g.resposta == () and g.terminou


def test_semente_deixa_a_geracao_reprodutivel():
    rng = np.random.default_rng(3)
    tabela = rng.normal(size=(200, len(VOCAB)))
    fn = lambda ids: tabela[len(ids)]
    g1 = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=1.0, top_k=5, semente=11)
    g2 = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=1.0, top_k=5, semente=11)
    g3 = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=1.0, top_k=5, semente=12)
    assert g1 == g2 and g1 != g3


def test_top_k_um_e_temperatura_zero_dao_o_mesmo():
    tabela = np.random.default_rng(5).normal(size=(200, len(VOCAB)))
    fn = lambda ids: tabela[len(ids)]
    a = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=0, semente=1)
    b = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=1.0, top_k=1, semente=2)
    assert a == b


def test_palavra_desconhecida_do_usuario_vira_unk_sem_quebrar():
    fn = roteiro({}, ruido=0.0)
    Gerador(VOCAB, fn).gerar(CTX, ["palavranuncavista"], temperatura=0, max_resposta=3)


def test_prompt_grande_demais_e_recusado():
    with pytest.raises(ValueError):
        Gerador(VOCAB, roteiro({})).gerar(CTX, ["oi"] * 40, temperatura=0)


def test_nenhuma_palavra_possivel_encerra_com_eos():
    def fn(ids):
        n = np.full(len(VOCAB), -np.inf)
        n[VOCAB.stoi["a_livre"]] = 0.0
        n[VOCAB.stoi["i_relato"]] = 0.0
        return n
    g = Gerador(VOCAB, fn).gerar(CTX, ["oi"], temperatura=0.5)
    assert g.terminou and g.resposta == ()



def test_ficha_sai_antes_da_resposta_e_ponteiro_so_aponta_palavra_que_existe():
    f = {10: "i_plano", 12: "a_estudo", 14: "f_dia_hoje", 15: "f_oque", 16: "<c9>", 17: "<resposta>", 18: "ok",
         19: "<eos>"}
    g = Gerador(VOCAB, roteiro(f)).gerar(CTX, ["oi"], set(), temperatura=0)
    assert g.ficha[:2] == ("f_dia_hoje", "f_oque") and "<c9>" not in g.ficha     # a frase só tem 1 palavra (<c0>)
    assert all(t not in c.FICHA_TOKENS for t in g.resposta)


def test_ficha_nunca_passa_do_limite():
    g = Gerador(VOCAB, roteiro({10: "i_plano", 12: "a_estudo"}, preferido="f_rep")).gerar(CTX, ["oi"], set(),
                                                                                       temperatura=0)
    assert len(g.ficha) == c.MAX_FICHA and set(g.ficha) == {"f_rep"} and "f_rep" not in g.resposta
