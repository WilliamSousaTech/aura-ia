"""Vocabulário do Transformer: uma lista fixa de tokens, cada um com um número (id).

Ordem (importa: o arquivo do vocabulário salvo no treino é o mesmo usado no servidor):
  1. especiais (`<pad>`, `<unk>`, `<bos>`, ...)  2. tokens de contexto (dia, hora, sensor, faixas)
  3. intenções  4. atividades  5. marcadores `<temp>`/`<umid>`  6. palavras (ordenadas)

Só as PALAVRAS vêm dos dados, e apenas do conjunto de TREINO (anti-vazamento): palavra que só aparece na
validação ou no teste vira `<unk>`, como aconteceria com uma palavra nova dita ao vivo. Os demais tokens são
fixos e existem sempre, mesmo que o treino nunca os tenha visto.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Sequence

from ia import contexto as c

ESPECIAIS = ("<pad>", "<unk>", "<bos>", "<eos>", "<usuario>", "<intencao>", "<atividade>", "<resposta>", "<ficha>")
VERSAO = 1


class Vocabulario:
    def __init__(self, tokens: Sequence[str]) -> None:
        tokens = list(tokens)
        if len(set(tokens)) != len(tokens):
            raise ValueError("vocabulário com tokens repetidos")
        faltando = [t for t in ESPECIAIS if t not in tokens]
        if faltando:
            raise ValueError(f"vocabulário sem tokens especiais: {faltando}")
        self.itos: List[str] = tokens
        self.stoi = {t: i for i, t in enumerate(tokens)}
        self.pad, self.unk = self.stoi["<pad>"], self.stoi["<unk>"]

    def __len__(self) -> int:
        return len(self.itos)

    def id(self, token: str) -> int:
        """Número do token; token desconhecido vira `<unk>`."""
        return self.stoi.get(token, self.unk)

    def token(self, i: int) -> str:
        return self.itos[i]

    def codificar(self, tokens: Iterable[str]) -> List[int]:
        return [self.id(t) for t in tokens]

    def decodificar(self, ids: Iterable[int]) -> List[str]:
        return [self.itos[i] for i in ids]

    def ids_de(self, tokens: Iterable[str]) -> List[int]:
        """Como `codificar`, mas levanta KeyError se algum token não existir (para tokens fixos)."""
        return [self.stoi[t] for t in tokens]

    def salvar(self, caminho) -> None:
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_text(json.dumps({"versao": VERSAO, "tokens": self.itos}, ensure_ascii=False, indent=0),
                           encoding="utf-8")

    @classmethod
    def carregar(cls, caminho) -> "Vocabulario":
        dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
        if not isinstance(dados, dict) or dados.get("versao") != VERSAO or not isinstance(dados.get("tokens"), list):
            raise ValueError(f"{caminho}: vocabulário em formato desconhecido")
        return cls(dados["tokens"])


def construir_vocabulario(atividades: Iterable[str], palavras_usuario: Iterable[str],
                          palavras_resposta: Iterable[str]) -> Vocabulario:
    """Vocabulário a partir das atividades e das palavras do conjunto de TREINO."""
    atividades = sorted(set(atividades) | {"livre"})
    fixos = (list(ESPECIAIS) + list(c.TOKENS_CONTEXTO) + list(c.INTENCAO_TOKENS)
             + [c.token_atividade(a) for a in atividades] + [c.token_relato(a) for a in atividades if a != "livre"]
             + list(c.MARCADORES) + list(c.FICHA_TOKENS))
    ja = set(fixos)
    palavras = sorted((set(palavras_usuario) | set(palavras_resposta)) - ja)
    return Vocabulario(fixos + palavras)
