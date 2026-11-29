"""Testes de servidor/respostas_modelo.py: limiares, reserva por regras e carga preguiçosa do modelo."""
import json
import logging
from pathlib import Path

import numpy as np
import pytest
import yaml

from ia import contexto as c
from ia import texto as tx
from ia.vocab import construir_vocabulario
from servidor import respostas_modelo as rm
from servidor import respostas_regras as rr

RAIZ = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
VOCAB = construir_vocabulario(["estudo", "faculdade", "academia"], ["oi", "estou", "estudando", "agora", "como", "esta", "a", "umidade"],
                              ["a", "umidade", "está", "em", "cerca", "de", "<umid>", "por", "cento", ".", "entendi", ",",
                               "você", "estudando", "bons", "estudos", "!", "<temp>"])


class Falso:
    """'Modelo' de mentira: segue um roteiro de tokens (valor pode ser um token ou uma tupla de tokens empatados)."""

    def __init__(self, falas, quebra=False):
        self.falas, self.quebra = falas, quebra

    def notas(self, ids):
        if self.quebra:
            raise RuntimeError("falhou")
        n = np.full(len(VOCAB), -5.0)
        alvo = self.falas.get(len(ids))
        for t in ((alvo,) if isinstance(alvo, str) else (alvo or ())):
            n[VOCAB.id(t)] = 10.0
        return n


def roteiro(fala, intencao, atividade, palavras, eos=True):
    base = 9 + len(tx.tokens_usuario(fala))          # <bos> + 6 de contexto + <usuario> + fala + <intencao>
    f = {base: f"i_{intencao}", base + 2: atividade if isinstance(atividade, tuple) else f"a_{atividade}"}
    pos = base + 4
    for p in palavras:
        f[pos] = p
        pos += 1
    if eos:
        f[pos] = "<eos>"
    return f


def estado(sensor=True, hora="10:07"):
    leitura = {"ha_segundos": 20, "temp_c": 27.44, "umid_pct": 40.2, "ldr": 2000} if sensor else None
    return {"leitura": leitura, "contexto": {"dia_semana": "qua", "hora_local": hora}}


def regra_de_reserva(texto, est, cfg):
    return {"resposta": "RESERVA", "origem_resposta": "provisorio", "incerteza": "", "intencao": "desconhecida"}


def responder_com(falas, **kw):
    return rm.criar_responder(Falso(falas, **kw), VOCAB, fallback=regra_de_reserva)


def test_resposta_do_modelo_troca_marcador_e_mostra_incerteza():
    fala = "como esta a umidade"
    r = responder_com(roteiro(fala, "umidade", "estudo", ["a", "umidade", "está", "em", "cerca", "de", "<umid>", "por", "cento", "."]))(fala, estado(), CFG)
    assert r["resposta"] == "A umidade está em cerca de 40,2 por cento."
    assert r["origem_resposta"] == "modelo" and r["intencao"] == "umidade"
    assert "Protótipo em calibração" in r["incerteza"] and "DHT11" in r["incerteza"] and "±5 %" in r["incerteza"]
    assert "Não tenho certeza" not in r["incerteza"]       # intenção com 100 % de confiança: sem aviso extra
    assert "atividade_relatada" not in r and "Atividade estimada" not in r["incerteza"]


def test_relato_com_confianca_pede_para_registrar_e_mostra_a_atividade():
    fala = "oi estou estudando agora"
    r = responder_com(roteiro(fala, "relato", "estudo", ["entendi", ",", "você", "estudando", "."]))(fala, estado(), CFG)
    assert r["atividade_relatada"] == "estudo" and r["atividade_estimada"] == "estudo"
    assert "Atividade estimada: estudo (confiança 100 %)" in r["incerteza"]


def test_relato_com_intencao_pouco_certa_nao_registra():
    fala = "oi estou estudando agora"
    f = roteiro(fala, "relato", "estudo", ["entendi", "."])
    f[9 + len(tx.tokens_usuario(fala))] = ("i_relato", "i_saudacao")           # 50 % de confiança na intenção: abaixo de 60 %
    r = responder_com(f)(fala, estado(), CFG)
    assert r["origem_resposta"] == "modelo" and r["intencao"] == "relato" and "atividade_relatada" not in r


@pytest.mark.parametrize("atividade, motivo", [("a_livre", "livre nunca é registrada"),
                                                (("a_estudo", "a_faculdade"), "confiança de 50 % é pouca")])
def test_relato_sem_confianca_ou_livre_nao_registra(atividade, motivo):
    fala = "oi estou estudando agora"
    f = roteiro(fala, "relato", "estudo", ["entendi", "."])
    base = 9 + len(tx.tokens_usuario(fala))
    f[base + 2] = atividade
    r = responder_com(f)(fala, estado(), CFG)
    assert r["origem_resposta"] == "modelo" and "atividade_relatada" not in r, motivo


def test_sem_leitura_nao_cita_dht11_e_marcador_nunca_aparece():
    fala = "como esta a umidade"
    r = responder_com(roteiro(fala, "umidade", "estudo", ["a", "umidade", "<umid>", "."]))(fala, estado(sensor=False), CFG)
    assert "<" not in r["resposta"] and "DHT11" not in r["incerteza"]


@pytest.mark.parametrize("texto", ["", "   ", "???", None])
def test_pergunta_vazia_vai_para_as_regras(texto):
    assert responder_com({})(texto, estado(), CFG)["resposta"] == "RESERVA"
