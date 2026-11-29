"""Formato da sequência que o Transformer lê e escreve. Este arquivo é o "contrato" entre treino e servidor.

    <bos>  d_qua h10 p_manha r_nenhum s_ok t_amena u_seca l_media   <usuario> mais tarde vou para a igreja
    <intencao>  i_plano  <atividade>  a_estudo  <ficha>  f_dia_hoje f_oque <c5>  <resposta>  combinado ! ... <eos>

- Até `<intencao>` é ENTRADA (o "prompt"): contexto + o que a pessoa disse.
- Daí em diante é SAÍDA, gerada token a token: a intenção, a atividade, a FICHA (o que dá para anotar: dia,
  período, hora e ponteiros <cN> para palavras da frase) e a resposta.
- No treino, a perda (erro) só conta a partir do primeiro token de saída: o modelo não é cobrado por
  "adivinhar" o contexto, que sempre vem pronto.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from ia import contexto as c

BLOCK_SIZE = 112         # tamanho máximo da sequência (o modelo nunca vê mais que isso)
MAX_RESPOSTA = 60        # tokens da resposta, sem contar <eos>
MARCADOR_INTENCAO = "<intencao>"
MARCADOR_ATIVIDADE = "<atividade>"
MARCADOR_RESPOSTA = "<resposta>"
MARCADOR_FICHA = "<ficha>"


def prompt(tokens_contexto: Sequence[str], tokens_usuario: Sequence[str]) -> List[str]:
    """Entrada do modelo: tudo o que ele recebe pronto."""
    return ["<bos>", *tokens_contexto, "<usuario>", *tokens_usuario, MARCADOR_INTENCAO]


def sequencia_completa(tokens_contexto: Sequence[str], tokens_usuario: Sequence[str], intencao: str, atividade: str,
                       resposta: Sequence[str], ficha: Sequence[str] = ()) -> Tuple[List[str], int]:
    """(tokens, inicio_da_saida). `inicio_da_saida` é o índice do primeiro token que o modelo deve gerar."""
    if len(resposta) > MAX_RESPOSTA:
        raise ValueError(f"resposta com {len(resposta)} tokens (máximo {MAX_RESPOSTA})")
    if len(ficha) > c.MAX_FICHA:
        raise ValueError(f"ficha com {len(ficha)} tokens (máximo {c.MAX_FICHA})")
    entrada = prompt(tokens_contexto, tokens_usuario)
    saida = [c.token_intencao(intencao), MARCADOR_ATIVIDADE, c.token_atividade(atividade), MARCADOR_FICHA, *ficha,
             MARCADOR_RESPOSTA, *resposta, "<eos>"]
    sequencia = entrada + saida
    if len(sequencia) > BLOCK_SIZE:
        raise ValueError(f"sequência com {len(sequencia)} tokens (máximo {BLOCK_SIZE})")
    return sequencia, len(entrada)
