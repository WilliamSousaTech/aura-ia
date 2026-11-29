"""Geração token a token. Só NumPy: roda igual no treino (com PyTorch) e no servidor (sem PyTorch).

Quem usa entrega uma função `logits_fn(ids) -> vetor de notas da PRÓXIMA palavra` (o modelo). Este módulo faz o resto:

  1. Lê o prompt (contexto + o que a pessoa disse).
  2. Escolhe a INTENÇÃO entre os tokens de intenção (o mais provável) e guarda a probabilidade.
  3. Escolhe a ATIVIDADE entre os tokens de atividade (o mais provável) e guarda a probabilidade.
  4. Escreve a RESPOSTA palavra por palavra, sorteando entre as mais prováveis (temperatura e top-k),
     até o modelo emitir `<eos>`.

Travas de segurança na escrita (não mudam o que o modelo aprendeu, só impedem saídas impossíveis):
  - tokens estruturais (contexto, intenção, atividade, `<bos>`...) nunca saem no meio da resposta;
  - os marcadores (`<temp>`, `<umid>`, `<prox>`, `<tempo>`) só podem sair se existir valor para eles.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Tuple

import numpy as np

from ia import contexto as c
from ia import sequencia as sq
from ia.vocab import Vocabulario

TEMPERATURA_PADRAO = 0.8      # 0.6 repetia demais as mesmas frases
TOP_K_PADRAO = 8


@dataclass(frozen=True)
class Geracao:
    intencao: str                  # nome sem prefixo (ex.: "umidade")
    prob_intencao: float           # probabilidade entre as intenções possíveis (0..1)
    atividade: str                 # slug
    prob_atividade: float          # probabilidade entre as atividades possíveis (0..1)
    resposta: Tuple[str, ...]      # tokens da resposta (com marcadores ainda sem valor)
    terminou: bool                 # True se o modelo emitiu <eos>; False se foi cortado
    ficha: Tuple[str, ...] = ()    # o que o modelo extraiu da frase (f_dia_hoje, f_oque, <c5>, ...)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


class Gerador:
    def __init__(self, vocab: Vocabulario, logits_fn: Callable[[List[int]], np.ndarray]) -> None:
        self.vocab = vocab
        self.logits_fn = logits_fn
        self.ids_intencao = vocab.ids_de(c.INTENCAO_TOKENS)
        self.ids_atividade = [i for i, t in enumerate(vocab.itos) if t.startswith("a_")]
        if not self.ids_atividade:
            raise ValueError("vocabulário sem tokens de atividade")
        fixos = [t for t in vocab.itos if t in ("<pad>", "<unk>", "<bos>", "<usuario>", "<intencao>", "<atividade>",
                                                "<resposta>") or t in c.TOKENS_CONTEXTO or t in c.INTENCAO_TOKENS
                 or t.startswith("a_") or t.startswith("r_") or t in c.FICHA_TOKENS or t == sq.MARCADOR_FICHA]
        self.proibidos_fixos = set(vocab.ids_de(fixos))
        self.id_eos = vocab.stoi["<eos>"]
        self.ids_marcador = {m: vocab.stoi[m] for m in c.MARCADORES}
        self.id_ficha, self.id_resposta = vocab.stoi[sq.MARCADOR_FICHA], vocab.stoi[sq.MARCADOR_RESPOSTA]
        self.ids_ficha_sem_copia = [vocab.stoi[t] for t in c.FICHA_TOKENS if t not in c.COPIAS]
        self.ids_copia = [vocab.stoi[t] for t in c.COPIAS]

    def gerar(self, tokens_contexto: Iterable[str], tokens_usuario: Iterable[str], valores_disponiveis: Iterable[str] = (),
              temperatura: float = TEMPERATURA_PADRAO, top_k: int = TOP_K_PADRAO, semente: Optional[int] = None,
              max_resposta: int = sq.MAX_RESPOSTA, proibir_marcadores_sem_valor: bool = True) -> Geracao:
        v = self.vocab
        rng = np.random.default_rng(semente)
        tokens_usuario = list(tokens_usuario)
        ids = v.codificar(sq.prompt(list(tokens_contexto), tokens_usuario))
        if len(ids) + 5 + max_resposta + 1 > sq.BLOCK_SIZE:
            raise ValueError("prompt grande demais para o tamanho do modelo")

        probs = _softmax(np.asarray(self.logits_fn(ids))[self.ids_intencao])
        k = int(np.argmax(probs))
        intencao, p_intencao = c.INTENCOES[k], float(probs[k])
        ids += [self.ids_intencao[k], v.stoi[sq.MARCADOR_ATIVIDADE]]

        probs = _softmax(np.asarray(self.logits_fn(ids))[self.ids_atividade])
        k = int(np.argmax(probs))
        atividade = c.slug_da_atividade(v.token(self.ids_atividade[k]))
        p_atividade = float(probs[k])
        ids += [self.ids_atividade[k], self.id_ficha]

        # FICHA: escolha gulosa entre os tokens de ficha; ponteiros só para posições que existem na frase
        n_palavras = len(tokens_usuario)
        validos = self.ids_ficha_sem_copia + self.ids_copia[:n_palavras] + [self.id_resposta]
        ficha: List[str] = []
        while len(ficha) < c.MAX_FICHA:
            notas = np.asarray(self.logits_fn(ids), dtype=np.float64)[validos]
            escolhido = validos[int(np.argmax(notas))]
            ids.append(escolhido)
            if escolhido == self.id_resposta:
                break
            ficha.append(v.token(escolhido))
        else:
            ids.append(self.id_resposta)

        proibidos = set(self.proibidos_fixos)
        if proibir_marcadores_sem_valor:
            disponiveis = set(valores_disponiveis)
            proibidos |= {i for m, i in self.ids_marcador.items() if m not in disponiveis}
        proibidos_lista = sorted(proibidos)

        resposta: List[str] = []
        terminou = False
        while len(resposta) < max_resposta and len(ids) < sq.BLOCK_SIZE:
            notas = np.asarray(self.logits_fn(ids), dtype=np.float64).copy()
            notas[proibidos_lista] = -np.inf
            token = self._escolher(notas, temperatura, top_k, rng)
            ids.append(token)
            if token == self.id_eos:
                terminou = True
                break
            resposta.append(v.token(token))
        return Geracao(intencao, p_intencao, atividade, p_atividade, tuple(resposta), terminou, tuple(ficha))

    def _escolher(self, notas: np.ndarray, temperatura: float, top_k: int, rng: np.random.Generator) -> int:
        finitas = np.isfinite(notas)
        if not finitas.any():
            return self.id_eos
        if temperatura <= 0 or top_k <= 1:
            return int(np.argmax(notas))
        k = min(top_k, int(finitas.sum()))
        melhores = np.argpartition(notas, -k)[-k:]
        p = _softmax(notas[melhores] / temperatura)
        return int(melhores[rng.choice(k, p=p)])
