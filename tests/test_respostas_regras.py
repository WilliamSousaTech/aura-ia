"""Testes de servidor/respostas_regras.py. Nenhum usa o relógio de verdade: cada teste escolhe o instante."""
import copy
import json
from datetime import datetime

import pytest

from coleta import regras
from coleta import rotina as ro
from coleta.baixar_firebase import Leitura
from coleta.rotina import carregar_rotina
from servidor import estado as es
from servidor import respostas_regras as rr

CFG = {
    "temperatura_c": {"limites": [26, 31]},
    "umidade_pct": {"limites": [30, 60]},
    "luz": {"invertido": False, "limites": [1200, 2800]},
}


def bloco(dias, ini, fim, atividade):
    return {"dias": dias, "inicio": ini, "fim": fim, "atividade": atividade}


ROTINA = carregar_rotina({"blocos": [bloco("seg-sex", "14:00", "18:00", "faculdade"),
                                     bloco("seg-sex", "20:00", "22:00", "academia")]})


def em(h, m=0):
    return datetime(2026, 11, 23, h, m, tzinfo=ro.FUSO_LOCAL)   # segunda-feira


def est(temp=27.4, umid=52.0, ldr=2000, atras=20, agora=None, rotina=ROTINA, avisos=(), leitura="padrao"):
    agora = agora or em(15, 30)
    lei = Leitura(int(agora.timestamp()) - atras, temp, umid, ldr) if leitura == "padrao" else leitura
    return es.montar_estado(lei, rotina, avisos, agora, CFG)


def resp(pergunta, estado=None, **kw):
    return rr.responder(pergunta, estado if estado is not None else est(**kw), CFG)


def txt(pergunta, **kw):
    return resp(pergunta, **kw)["resposta"]


# ======================================================================================
# Normalização e intenção
# ======================================================================================
@pytest.mark.parametrize("entrada,esperado", [
    ("Está CALOR?!", "esta calor"), ("  almoço\te   JANTAR\n", "almoco e jantar"), ("São Paulo", "sao paulo"),
    ("a-b_c", "a b c"), ("", ""), ("???", ""), ("ÇÃÕ", "cao"), ("Ünïcödé", "unicode"),
    ("a1b", "a1b"), ("27 graus!", "27 graus"), ("2026-11-23", "2026 11 23"), ("a9b", "a9b"), ("a0b", "a0b"),
])
def test_normalizar(entrada, esperado):
    assert rr.normalizar(entrada) == esperado


@pytest.mark.parametrize("nao_texto", [None, 5, 1.5, [], {}, b"calor", True])
def test_normalizar_nao_texto_vira_vazio(nao_texto):
    assert rr.normalizar(nao_texto) == ""
    assert rr.detectar_intencao(nao_texto) == "vazio"


@pytest.mark.parametrize("pergunta,intencao", [
    # vazio
    ("", "vazio"), ("   ", "vazio"), ("???", "vazio"), ("!!!", "vazio"),
    # saudação
    ("oi", "saudacao"), ("Olá!", "saudacao"), ("Bom dia", "saudacao"), ("boa tarde", "saudacao"), ("opa", "saudacao"),
    # histórico
    ("Resumo do dia", "historico"), ("Isso é normal para esta hora?", "historico"), ("como foi ontem", "historico"),
    ("qual a média de hoje?", "historico"), ("vai esquentar amanhã?", "historico"), ("previsão do tempo", "historico"),
    ("o que costuma acontecer?", "historico"),
    # conselho
    ("O que devo fazer agora?", "conselho"), ("me dá uma dica", "conselho"), ("o que você recomenda?", "conselho"),
    ("posso abrir a janela?", "conselho"), ("Está calor, o que faço?", "conselho"), ("o que você sugere?", "conselho"),
    ("preciso de algum cuidado?", "conselho"), ("me sugira algo", "conselho"),
    # rotina
    ("Qual a próxima atividade?", "rotina"), ("o que tenho depois?", "rotina"), ("Qual o meu horário?", "rotina"),
    ("quando é a aula?", "rotina"), ("Tenho aula hoje?", "rotina"), ("e a academia?", "rotina"),
    ("Qual minha rotina?", "rotina"),
    # temperatura
    ("Está calor?", "temperatura"), ("ta quente aqui", "temperatura"), ("qual a temperatura?", "temperatura"),
    ("quantos graus?", "temperatura"), ("está frio?", "temperatura"), ("Tá abafado?", "temperatura"),
    # umidade
    ("Qual a umidade?", "umidade"), ("o ar está seco?", "umidade"), ("tá úmido?", "umidade"),
    # luz
    ("Está escuro?", "luz"), ("tem luz?", "luz"), ("Está claro aqui?", "luz"), ("tá iluminado?", "luz"),
    ("tem sol?", "luz"), ("tem claridade?", "luz"), ("Qual a luminosidade?", "luz"),
    # ambiente
    ("Como está o ambiente?", "ambiente"), ("como esta o quarto", "ambiente"), ("tudo bem?", "ambiente"),
    ("status", "ambiente"), ("me mostre os dados", "ambiente"), ("como tá?", "ambiente"),
    ("calor e umidade", "ambiente"), ("Está calor e escuro?", "ambiente"), ("umidade e luz", "ambiente"),
    # desconhecida
    ("blablabla", "desconhecida"), ("quem é você?", "desconhecida"), ("qual a capital da França?", "desconhecida"),
    ("conte uma piada", "desconhecida"),
])
def test_intencao(pergunta, intencao):
    assert rr.detectar_intencao(pergunta) == intencao


@pytest.mark.parametrize("pergunta,intencao", [
    ("oi está calor?", "temperatura"),                    # sensor vence a saudação
    ("Oi, como está o ambiente?", "ambiente"),
    ("Está calor, o que faço?", "conselho"),              # conselho vence o sensor
    ("Tenho aula quando estiver calor?", "rotina"),       # palavra forte de rotina vence o sensor
    ("A faculdade está quente?", "temperatura"),          # palavra fraca de rotina perde para o sensor
    ("o que tenho na academia depois?", "rotina"),
    ("vai estar calor amanhã?", "historico"),             # histórico vence tudo
    ("ESTÁ CALOR???", "temperatura"), ("está   calor\n", "temperatura"), ("Está-calor", "temperatura"),
    ("ESTA CALOR", "temperatura"), ("esta calor", "temperatura"),
    ("vai esquentar amanhã, o que devo fazer?", "historico"),      # histórico vence conselho
    ("o que devo fazer depois?", "conselho"),                      # conselho vence rotina forte
    ("oi pessoal como vai", "saudacao"), ("bom dia pessoal", "saudacao"),
    ("oi pessoal como vai você", "desconhecida"),                  # saudação só com até 4 palavras
    ("medicamento", "desconhecida"), ("paranormal", "desconhecida"), ("satisfazer", "desconhecida"),
    ("recalor", "desconhecida"), ("xumido", "desconhecida"),       # a raiz casa só o começo da palavra
])
def test_prioridades_e_variacoes(pergunta, intencao):
    assert rr.detectar_intencao(pergunta) == intencao


def test_so_a_primeira_parte_da_pergunta_conta():
    assert rr.detectar_intencao("x " * 200 + "calor") == "desconhecida"       # "calor" passa de 300 caracteres
    assert rr.detectar_intencao("calor " + "x" * 10_000) == "temperatura"
    assert rr.LIMITE_PERGUNTA == 300


def test_palavra_exata_sol_nao_casa_com_solucao():
    assert rr.detectar_intencao("qual a solução?") == "desconhecida"
    assert rr.detectar_intencao("tem sol?") == "luz"
