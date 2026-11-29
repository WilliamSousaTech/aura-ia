"""Formato da sequência que o Transformer lê e escreve. Este arquivo é o "contrato" entre treino e servidor.

    <bos>  d_qua h10 s_ok t_amena u_seca l_media   <usuario> oi estou estudando agora   <intencao>
    i_relato  <atividade>  a_estudo  <resposta>  entendi , você está estudando agora . ...  <eos>

- Até `<intencao>` é ENTRADA (o "prompt"): contexto + o que a pessoa disse.
- Daí em diante é SAÍDA, gerada token a token: a intenção, a atividade e a resposta.
- No treino, a perda (erro) só conta a partir do primeiro token de saída: o modelo não é cobrado por
  "adivinhar" o contexto, que sempre vem pronto.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from ia import contexto as c

BLOCK_SIZE = 96          # tamanho máximo da sequência (o modelo nunca vê mais que isso)
MAX_RESPOSTA = 60        # tokens da resposta, sem contar <eos>
MARCADOR_INTENCAO = "<intencao>"
MARCADOR_ATIVIDADE = "<atividade>"
MARCADOR_RESPOSTA = "<resposta>"


def prompt(tokens_contexto: Sequence[str], tokens_usuario: Sequence[str]) -> List[str]:
    """Entrada do modelo: tudo o que ele recebe pronto."""
    return ["<bos>", *tokens_contexto, "<usuario>", *tokens_usuario, MARCADOR_INTENCAO]


def sequencia_completa(tokens_contexto: Sequence[str], tokens_usuario: Sequence[str], intencao: str, atividade: str,
                       resposta: Sequence[str]) -> Tuple[List[str], int]:
    """(tokens, inicio_da_saida). `inicio_da_saida` é o índice do primeiro token que o modelo deve gerar."""
    if len(resposta) > MAX_RESPOSTA:
        raise ValueError(f"resposta com {len(resposta)} tokens (máximo {MAX_RESPOSTA})")
    entrada = prompt(tokens_contexto, tokens_usuario)
    saida = [c.token_intencao(intencao), MARCADOR_ATIVIDADE, c.token_atividade(atividade), MARCADOR_RESPOSTA,
             *resposta, "<eos>"]
    sequencia = entrada + saida
    if len(sequencia) > BLOCK_SIZE:
        raise ValueError(f"sequência com {len(sequencia)} tokens (máximo {BLOCK_SIZE})")
    return sequencia, len(entrada)
