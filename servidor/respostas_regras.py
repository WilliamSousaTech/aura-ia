"""Respostas provisórias por regras para POST /perguntar. Lógica pura: sem rede, sem relógio, sem sorteio.

Valem até o Transformer estar treinado (aí `origem_resposta` passa a "modelo"). Depois disso este módulo
continua útil de duas formas: gera os textos de treino a partir de leituras reais (o "professor" do modelo)
e serve de comparação (o conselho que o modelo gerou concorda com a regra?).

Entrada: a pergunta e o dicionário de servidor/estado.montar_estado. Saída:
    {"resposta", "origem_resposta": "provisorio", "incerteza", "intencao"}

Regras de honestidade:
- sem leitura, leitura muito antiga ou sensor com falha: diz isso em vez de dar um número;
- histórico (normal para a hora, resumo do dia, previsão): diz que ainda não sabe;
- a pergunta nunca é repetida na resposta (nada do que o usuário digitou volta para a tela);
- linguagem de estimativa ("cerca de") e a incerteza do DHT11 junto de toda resposta que usa o sensor.

A intenção é achada por palavras-chave em texto normalizado (sem acento, minúsculo). É simples de propósito:
pergunta fora do padrão cai em "desconhecida", que lista o que sabemos responder.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List, Optional

from coleta import regras
from servidor import estado as es

LIMITE_PERGUNTA = 300          # caracteres: o resto da pergunta é ignorado
LEMBRETE_MIN = 60              # avisa da próxima atividade se ela começa em até tanto tempo
LEITURA_VELHA_S = 180          # acima disso a resposta ganha um aviso de idade (o ESP32 manda 1 por minuto)
LEITURA_MUITO_VELHA_S = 1800   # acima disso não damos números: não dá para dizer "como está agora"
ORIGEM = "provisorio"
INTENCOES = ("vazio", "saudacao", "historico", "conselho", "rotina", "temperatura", "umidade", "luz", "ambiente",
             "desconhecida")

NOMES_ATIVIDADE = {
    "trabalho": "trabalho", "faculdade": "faculdade", "academia": "academia", "estudo": "estudo",
    "projeto": "projeto", "freela": "freela", "descanso": "descanso", "dormir": "dormir",
    "compromisso": "compromisso", "se_arrumar": "se arrumar", "almoco_livre": "almoço e tempo livre",
    "manha_livre": "manhã livre", "jantar_dormir": "jantar e hora de dormir", "livre": "tempo livre",
}
_TEMP_DESC = {"amena": "agradável", "quente": "quente", "muito_quente": "muito quente"}
_UMID_DESC = {"seca": "o ar está seco", "confortavel": "está confortável", "umida": "o ar está úmido"}
_UMID_CURTA = {"seca": "seca", "confortavel": "confortável", "umida": "úmida"}
_LUZ_CURTA = {"baixa": "luz baixa", "media": "luz moderada", "alta": "luz alta"}
_QUENTES = ("quente", "muito_quente")
_ACOES_LUZ = ("acender uma luz", "fechar a cortina")

# Palavras-chave. "Raízes" casam o começo da palavra (umid -> umidade, umido); "exatas" casam a palavra inteira.
_SAUDACOES = {"oi", "ola", "opa", "eae", "salve", "bom", "boa", "hey", "hello"}
_HISTORICO = ("resum", "histor", "ontem", "semana", "costum", "normal", "tipic", "comum", "media", "tendenc",
              "previs", "amanha")
_CONSELHO = ("fazer", "faco", "devo", "deveria", "recomend", "suger", "sugir", "sugest", "dica", "conselh", "preciso",
             "posso", "vale")
_ROTINA_FORTE = ("rotina", "proxim", "depois", "agenda", "horario", "quando", "atividade", "compromiss",
                 "cronograma")
_ROTINA_FRACA = ("aula", "faculdade", "academia", "trabalho", "estud", "projeto", "freela", "almoc", "jantar",
                 "dormir")
_TEMPERATURA = ("calor", "quent", "esquent", "frio", "fria", "temperatur", "grau", "abafad", "fresc")
_UMIDADE = ("umid", "seco", "seca", "ressec")
_LUZ = ("luz", "claro", "clara", "escur", "iluminad", "lampada", "claridade", "luminos")
_LUZ_EXATAS = {"sol", "solar"}
_AMBIENTE = ("ambiente", "quarto", "situacao", "status", "leitura", "sensor", "dados", "clima")
_AMBIENTE_FRASES = (" como esta ", " como ta ", " tudo bem ")


# ======================================================================================
# Texto: normalização e intenção
# ======================================================================================
def normalizar(texto) -> str:
    """Minúsculo, sem acento, só letras e dígitos separados por um espaço. Não-texto vira ''."""
    if not isinstance(texto, str):
        return ""
    t = unicodedata.normalize("NFKD", texto).casefold()
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def _tem(tokens: Iterable[str], raizes: Iterable[str]) -> bool:
    raizes = tuple(raizes)
    return any(tok.startswith(raizes) for tok in tokens)


def detectar_intencao(texto) -> str:
    """Uma das INTENCOES. Ordem de prioridade: histórico, conselho, rotina explícita, sensor, ambiente, ..."""
    t = normalizar(texto[:LIMITE_PERGUNTA] if isinstance(texto, str) else texto)
    if not t:
        return "vazio"
    tokens = t.split()
    if _tem(tokens, _HISTORICO):
        return "historico"
    if _tem(tokens, _CONSELHO):
        return "conselho"
    if _tem(tokens, _ROTINA_FORTE):
        return "rotina"
    assuntos = [
        _tem(tokens, _TEMPERATURA),
        _tem(tokens, _UMIDADE),
        _tem(tokens, _LUZ) or bool(_LUZ_EXATAS.intersection(tokens)),
    ]
    if sum(assuntos) > 1:
        return "ambiente"
    if assuntos[0]:
        return "temperatura"
    if assuntos[1]:
        return "umidade"
    if assuntos[2]:
        return "luz"
    if _tem(tokens, _AMBIENTE) or any(f in f" {t} " for f in _AMBIENTE_FRASES):
        return "ambiente"
    if tokens[0] in _SAUDACOES and len(tokens) <= 4:
        return "saudacao"
    if _tem(tokens, _ROTINA_FRACA):
        return "rotina"
    return "desconhecida"


# ======================================================================================
# Formatação
# ======================================================================================
def _dec(x: float) -> str:
    r = round(x, 1)
    return str(int(r)) if r == int(r) else f"{r:.1f}".replace(".", ",")


def _juntar(partes: List[str]) -> str:
    return partes[0] if len(partes) == 1 else ", ".join(partes[:-1]) + " e " + partes[-1]


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def _duracao_min(minutos: int) -> str:
    h, m = divmod(int(minutos), 60)
    partes = []
    if h:
        partes.append(_plural(h, "hora", "horas"))
    if m or not h:
        partes.append(_plural(m, "minuto", "minutos"))
    return " e ".join(partes)


def _duracao_s(segundos: int) -> str:
    return _plural(int(segundos), "segundo", "segundos") if segundos < 60 else _duracao_min(int(segundos) // 60)


def nome_atividade(slug) -> str:
    if not isinstance(slug, str) or not slug:
        return NOMES_ATIVIDADE["livre"]
    return NOMES_ATIVIDADE.get(slug, slug.replace("_", " "))


# ======================================================================================
# Situação do sensor
# ======================================================================================
@dataclass(frozen=True)
class Situacao:
    estado: str                       # "ok" | "sem_leitura" | "muito_velha"
    idade_s: Optional[int] = None
    temp: Optional[float] = None
    umid: Optional[float] = None
    ldr: Optional[float] = None
    temp_cat: Optional[str] = None
    umid_cat: Optional[str] = None
    luz_cat: Optional[str] = None


def _situacao(estado, cfg: dict) -> Situacao:
    leitura = estado.get("leitura") if isinstance(estado, dict) else None
    if not isinstance(leitura, dict):
        return Situacao("sem_leitura")
    idade = es._numero(leitura.get("ha_segundos"))
    idade_s = None if idade is None else int(idade)    # só é comparada com limites e mostrada acima deles
    if idade_s is not None and idade_s > LEITURA_MUITO_VELHA_S:
        return Situacao("muito_velha", idade_s)
    temp, umid, ldr = (es._numero(leitura.get(c)) for c in ("temp_c", "umid_pct", "ldr"))
    return Situacao(
        "ok", idade_s, temp, umid, ldr,
        regras.categorizar(temp, cfg["temperatura_c"]["limites"], regras.TEMP_NOMES) if temp is not None else None,
        regras.categorizar(umid, cfg["umidade_pct"]["limites"], regras.UMID_NOMES) if umid is not None else None,
        es.categoria_luz(ldr, cfg) if ldr is not None else None,
    )


def _bloqueio(s: Situacao) -> Optional[str]:
    """Texto de recusa quando não há leitura utilizável; None se pode responder com números."""
    if s.estado == "sem_leitura":
        return "Ainda não chegou nenhuma leitura do ESP32. Confira se ele está ligado e com Wi-Fi."
    if s.estado == "muito_velha":
        return (f"A última leitura é de há {_duracao_s(s.idade_s)}, então não dá para dizer como está agora. "
                "Confira se o ESP32 está ligado e com Wi-Fi.")
    return None


def _nota_idade(s: Situacao) -> str:
    if s.idade_s is not None and s.idade_s > LEITURA_VELHA_S:
        return f"Atenção: esta leitura tem {_duracao_s(s.idade_s)}."
    return ""


def _faltas(s: Situacao) -> str:
    nomes = [n for n, v in (("temperatura", s.temp), ("umidade", s.umid), ("luz", s.ldr)) if v is None]
    return ("O sensor não mandou: " + _juntar(nomes) + ".") if nomes else ""


def _acoes(temp_cat: Optional[str], umid_cat: Optional[str], luz_cat: Optional[str]) -> List[str]:
    """Ações de regras.acoes_recomendadas + 'beber água' com calor (categoria ausente = neutra)."""
    brutas = regras.acoes_recomendadas(temp_cat or "amena", umid_cat or "confortavel", luz_cat or "media")
    acoes: List[str] = []
    for item in brutas:
        for parte in item.split(" e "):    # "ligar o ventilador e beber água" vira dois itens: a lista fica com um só "e"
            if parte not in acoes:
                acoes.append(parte)
    if temp_cat in _QUENTES and "beber água" not in acoes:
        acoes.append("beber água")
    return acoes


def _vale(acoes: List[str]) -> str:
    return ("Vale " + _juntar(acoes) + ".") if acoes else ""


def _juntar_frases(*frases: str) -> str:
    return " ".join(f for f in frases if f)


# ======================================================================================
# Respostas por intenção
# ======================================================================================
def _r_temperatura(s: Situacao) -> str:
    if s.temp is None:
        return "O sensor não mandou a temperatura na última leitura."
    base = f"A temperatura está em cerca de {_dec(s.temp)} °C, {_TEMP_DESC[s.temp_cat]}."
    return _juntar_frases(base, _vale(_acoes(s.temp_cat, None, None)), _nota_idade(s))


def _r_umidade(s: Situacao) -> str:
    if s.umid is None:
        return "O sensor não mandou a umidade na última leitura."
    base = f"A umidade está em cerca de {_dec(s.umid)} %, {_UMID_DESC[s.umid_cat]}."
    return _juntar_frases(base, _vale(_acoes(None, s.umid_cat, None)), _nota_idade(s))


def _r_luz(s: Situacao) -> str:
    if s.ldr is None:
        return "O sensor de luz não mandou valor na última leitura."
    base = {"baixa": "Está pouco iluminado.", "media": "A luz está moderada.", "alta": "Está bem iluminado."}[s.luz_cat]
    so_luz = [a for a in _acoes(s.temp_cat, None, s.luz_cat) if a in _ACOES_LUZ]
    return _juntar_frases(base, _vale(so_luz), _nota_idade(s))


def _r_ambiente(s: Situacao) -> str:
    partes = []
    if s.temp is not None:
        partes.append(f"{_dec(s.temp)} °C ({_TEMP_DESC[s.temp_cat]})")
    if s.umid is not None:
        partes.append(f"umidade de {_dec(s.umid)} % ({_UMID_CURTA[s.umid_cat]})")
    if s.ldr is not None:
        partes.append(_LUZ_CURTA[s.luz_cat])
    if not partes:
        return "O sensor não mandou nenhum valor na última leitura."
    base = "O ambiente está assim: " + _juntar(partes) + "."
    return _juntar_frases(base, _faltas(s), _vale(_acoes(s.temp_cat, s.umid_cat, s.luz_cat)), _nota_idade(s))


def _contexto(estado) -> Optional[dict]:
    ctx = estado.get("contexto") if isinstance(estado, dict) else None
    return ctx if isinstance(ctx, dict) else None


def _minutos(valor) -> Optional[int]:
    n = es._numero(valor)
    return None if n is None else max(0, int(n))


def _frase_agora(ctx: dict, sempre: bool) -> str:
    atividade, origem = ctx.get("atividade"), ctx.get("origem")
    if origem == "aviso":
        return f"Você avisou que está em {nome_atividade(atividade)}."
    if origem == "rotina":
        return f"Pela rotina, agora é {nome_atividade(atividade)}."
    if origem == "livre":
        return "Agora não há nada na rotina: tempo livre." if sempre else ""
    return f"Agora: {nome_atividade(atividade)}." if sempre else ""


def _lembrete(ctx: dict) -> str:
    minutos = _minutos(ctx.get("minutos_ate_proxima"))
    if not ctx.get("proxima") or minutos is None or minutos > LEMBRETE_MIN:
        return ""
    if minutos == 0:
        return f"Está na hora: {nome_atividade(ctx['proxima'])}."
    return f"Daqui a {_duracao_min(minutos)}: {nome_atividade(ctx['proxima'])}."


def _r_conselho(s: Situacao, ctx: Optional[dict]) -> str:
    bloqueio = _bloqueio(s)
    if bloqueio:
        ambiente = bloqueio
    else:
        acoes = _acoes(s.temp_cat, s.umid_cat, s.luz_cat)
        ambiente = _juntar_frases(
            ("Pelo ambiente, vale " + _juntar(acoes) + ".") if acoes
            else "O ambiente está tranquilo, não vejo nada para ajustar.",
            _faltas(s), _nota_idade(s))
    if ctx is None:
        return ambiente
    return _juntar_frases(ambiente, _frase_agora(ctx, sempre=False), _lembrete(ctx))


def _r_rotina(ctx: Optional[dict]) -> str:
    if ctx is None:
        return "Não tenho informação da sua rotina agora."
    minutos = _minutos(ctx.get("minutos_ate_proxima"))
    if ctx.get("proxima") and minutos is not None:
        depois = f"Depois: {nome_atividade(ctx['proxima'])} em {_duracao_min(minutos)}."
    else:
        depois = "Não há nada previsto nos próximos dias."
    return _juntar_frases(_frase_agora(ctx, sempre=True), depois)


_TEXTO_HISTORICO = (
    "Ainda não sei comparar com o que é normal para esta hora, resumir o dia nem prever o que vem. "
    "Isso precisa de vários dias de leituras guardadas, e esta versão provisória não usa o histórico."
)
_TEXTO_SAUDACAO = ("Oi! Posso falar da temperatura, da umidade, da luz e da sua rotina. "
                   "Pergunte, por exemplo: \"está calor?\" ou \"o que devo fazer agora?\".")
_TEXTO_DESCONHECIDA = ("Essa pergunta foge do que eu sei. Eu só falo do seu ambiente (temperatura, umidade e luz) "
                       "e da sua rotina. Para assuntos gerais, vale pesquisar no Google.")
_TEXTO_VAZIO = "Digite ou fale uma pergunta, por exemplo: \"está calor?\"."
_SENSORES = ("temperatura", "umidade", "luz", "ambiente")


def _incerteza(usou_sensor: bool) -> str:
    base = "Resposta por regras, não pelo modelo treinado."
    if not usou_sensor:
        return base
    return (f"{base} DHT11: erro típico de ±{es.INCERTEZA_SENSOR['temp_c']:g} °C e "
            f"±{es.INCERTEZA_SENSOR['umid_pct']:g} % de umidade.")


def recusar() -> dict:
    """Resposta padrão para pergunta fora do assunto (nenhuma ação, nada gravado)."""
    return {"resposta": _TEXTO_DESCONHECIDA, "origem_resposta": ORIGEM, "incerteza": _incerteza(False),
            "intencao": "desconhecida"}


def responder(texto, estado: dict, cfg: dict) -> dict:
    """Resposta provisória para a pergunta, a partir do estado montado por servidor/estado.montar_estado."""
    intencao = detectar_intencao(texto)
    s = _situacao(estado, cfg)
    ctx = _contexto(estado)
    usou_sensor = False
    if intencao in _SENSORES:
        bloqueio = _bloqueio(s)
        if bloqueio:
            resposta = bloqueio
        else:
            resposta = {"temperatura": _r_temperatura, "umidade": _r_umidade, "luz": _r_luz,
                        "ambiente": _r_ambiente}[intencao](s)
            usou_sensor = True
    elif intencao == "conselho":
        resposta = _r_conselho(s, ctx)
        usou_sensor = s.estado == "ok"
    elif intencao == "rotina":
        resposta = _r_rotina(ctx)
    elif intencao == "historico":
        resposta = _TEXTO_HISTORICO
    elif intencao == "saudacao":
        resposta = _TEXTO_SAUDACAO
    elif intencao == "vazio":
        resposta = _TEXTO_VAZIO
    else:
        resposta = _TEXTO_DESCONHECIDA
    return {"resposta": resposta, "origem_resposta": ORIGEM, "incerteza": _incerteza(usou_sensor), "intencao": intencao}
