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
    f = {tam_prompt: f"i_{intencao}", tam_prompt + 2: f"a_{atividade}"}
    pos = tam_prompt + 4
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
