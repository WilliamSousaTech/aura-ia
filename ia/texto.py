"""Texto <-> tokens. Lógica pura, sem dependência de PyTorch nem de framework web.

Dois lados, duas regras, de propósito:
- O que a PESSOA escreve é normalizado: minúsculo, sem acento, sem pontuação (o reconhecimento de voz e o
  teclado do celular erram acentos o tempo todo). "Tô com calor?" vira "to com calor".
- O que o MODELO escreve mantém o acento (é o que aparece na tela), em minúsculo, com a pontuação
  separada em tokens próprios. Ao mostrar, `juntar_resposta` cola a pontuação e põe as maiúsculas.

Os marcadores `<temp>` e `<umid>` são tokens únicos: o modelo os escreve e o servidor troca pelo valor medido.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List

from ia.contexto import MARCADORES

MAX_TOKENS_USUARIO = 12        # o que passar disso é cortado (o contexto do modelo é curto)
PONTUACAO = (",", ".", "!", "?", ":")
_SIGLAS = {"esp32": "ESP32", "dht11": "DHT11", "ldr": "LDR", "wi-fi": "Wi-Fi",
           "aura": "Aura", "google": "Google", "mlops": "MLOps"}          # siglas e nomes próprios
_RE_MARCADOR = re.compile("|".join(re.escape(m) for m in MARCADORES))
_RE_RESPOSTA = re.compile("|".join(re.escape(m) for m in MARCADORES) + r"|[a-zà-ÿ0-9]+(?:-[a-zà-ÿ0-9]+)*|[,.!?:]")
PERGUNTA = "?"                 # único sinal que sobra do que a pessoa escreve: separa pergunta de relato
DESCONHECIDA = "<unk>"        # o mesmo token especial de ia/vocab.py: palavra que o treino nunca viu
# Palavras "vazias": não dizem o assunto. Ficam fora da conta de palavras desconhecidas e nunca são mascaradas.
PALAVRAS_VAZIAS = frozenset({"o", "a", "os", "as", "um", "uma", "e", "de", "do", "da", "dos", "das", "que", "em", "no",
                             "na", "nos", "nas", "pra", "para", "por", "com", "me", "eu", "voce", "se", "isso", "esse",
                             "essa", "foi", "ser", "sobre", "qual", "quem", "como", "porque", PERGUNTA})


def palavras_de_assunto(fala):
    """As palavras da fala que carregam o assunto (sem as vazias e sem o '?')."""
    return [p for p in fala if p not in PALAVRAS_VAZIAS]


# Palavras de TEMPO: dizem QUANDO, nunca O QUE. Um plano cujo "o que" só tem isso ("de", "hoje", "as 19") é lixo.
PALAVRAS_DE_TEMPO = frozenset({"hoje", "amanha", "ontem", "agora", "depois", "mais", "tarde", "cedo", "manha", "noite",
                               "madrugada", "dia", "dias", "semana", "hora", "horas", "h", "min", "minutos", "pelo",
                               "pela", "ao", "aos", "segunda", "terca", "quarta", "quinta", "sexta", "sabado", "domingo",
                               "feira", "toda", "todo", "todas", "todos", "vez"})
_RE_NUMERO_OU_HORA = re.compile(r"\d+h?|\d+h\d+")


def nome_util(texto) -> bool:
    """True se o texto copiado para a memória tem ao menos uma palavra de conteúdo (não vazia, não tempo, não número).

    "igreja" e "prova de cálculo" passam; "de", "hoje", "as 19" e "hoje, hoje" não passam."""
    if isinstance(texto, (list, tuple)):
        texto = " ".join(str(t) for t in texto)
    if not isinstance(texto, str):
        return False
    for t in tokens_usuario(texto, maximo=64):
        if t != PERGUNTA and t not in PALAVRAS_VAZIAS and t not in PALAVRAS_DE_TEMPO \
                and not _RE_NUMERO_OU_HORA.fullmatch(t):
            return True
    return False
_RE_USUARIO = re.compile(r"[a-z0-9]+")
# Jeito de digitar no celular -> forma completa (o vocabulário do treino só tem a forma completa).
ABREVIACOES = {"vc": "voce", "vcs": "voces", "ce": "voce", "tb": "tambem", "tbm": "tambem", "pq": "porque",
               "q": "que", "oq": "o que", "hj": "hoje", "amnh": "amanha", "td": "tudo", "blz": "beleza",
               "obg": "obrigado", "vlw": "valeu", "msm": "mesmo", "n": "nao", "agr": "agora", "prof": "professor",
               "profa": "professora", "mt": "muito", "mto": "muito", "fds": "fim de semana", "sab": "sabado",
               "dom": "domingo", "qd": "quando", "qnd": "quando", "facul": "faculdade"}


def normalizar_usuario(texto) -> str:
    """minúsculo, sem acento; qualquer coisa que não seja letra ou número vira espaço."""
    if not isinstance(texto, str):
        return ""
    sem_acento = "".join(c for c in unicodedata.normalize("NFKD", texto.lower()) if not unicodedata.combining(c))
    return " ".join(ABREVIACOES.get(p, p) for p in _RE_USUARIO.findall(sem_acento))


def tokens_usuario(texto, maximo: int = MAX_TOKENS_USUARIO) -> List[str]:
    """Palavras da pessoa, normalizadas, no máximo `maximo` (as primeiras), mais '?' no fim se ela perguntou."""
    palavras = normalizar_usuario(texto).split()[:maximo]
    if palavras and isinstance(texto, str) and "?" in texto:
        palavras.append(PERGUNTA)
    return palavras


def palavras_originais(texto, maximo: int = MAX_TOKENS_USUARIO) -> List[str]:
    """As palavras como a pessoa escreveu (com acento e maiúscula), alinhadas 1 a 1 com tokens_usuario (sem o "?").

    Serve para o servidor copiar "Gabriel" ou "cálculo" quando o modelo aponta <c3>."""
    if not isinstance(texto, str):
        return []
    saida: List[str] = []
    for original in re.findall(r"[^\W_]+", texto):
        sem_acento = "".join(c for c in unicodedata.normalize("NFKD", original.lower()) if not unicodedata.combining(c))
        for pedaco in _RE_USUARIO.findall(sem_acento):
            expandido = ABREVIACOES.get(pedaco, pedaco).split()
            saida += [original if len(expandido) == 1 and expandido[0] == pedaco else e for e in expandido]
    return saida[:maximo]


def tokens_resposta(texto) -> List[str]:
    """Tokens da resposta do modelo: palavras com acento, pontuação separada, marcadores inteiros."""
    if not isinstance(texto, str):
        return []
    return _RE_RESPOSTA.findall(texto.lower())


def juntar_resposta(tokens: Iterable[str]) -> str:
    """Tokens -> frase para mostrar: pontuação colada na palavra anterior e maiúscula no início de cada frase."""
    partes: List[str] = []
    maiuscula = True
    for tok in tokens:
        if tok in PONTUACAO:
            if partes:
                partes[-1] += tok
            else:
                partes.append(tok)
            maiuscula = tok in (".", "!", "?")
            continue
        palavra = _SIGLAS.get(tok, tok)
        if maiuscula and palavra not in MARCADORES and palavra[:1].isalpha():
            palavra = palavra[:1].upper() + palavra[1:]
        partes.append(palavra)
        maiuscula = False
    return " ".join(partes)


def marcadores_em(texto: str) -> List[str]:
    """Marcadores `<temp>`/`<umid>` presentes no texto, na ordem em que aparecem."""
    return _RE_MARCADOR.findall(texto or "")


def marcadores_sem_valor(texto: str, valores: Dict[str, str]) -> List[str]:
    """Marcadores do texto para os quais NÃO há valor medido (se não for vazio, não dá para mostrar a resposta)."""
    return [m for m in marcadores_em(texto) if m not in valores]


def substituir_marcadores(texto: str, valores: Dict[str, str]) -> str:
    """Troca cada marcador pelo valor real. Marcador sem valor levanta KeyError (nunca mostramos '<umid>')."""
    faltando = marcadores_sem_valor(texto, valores)
    if faltando:
        raise KeyError(faltando[0])
    for marcador in MARCADORES:
        if marcador in valores:
            texto = texto.replace(marcador, valores[marcador])
    return texto
