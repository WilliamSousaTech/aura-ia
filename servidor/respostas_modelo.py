"""Respostas geradas pelo Transformer treinado (NumPy), com as regras como reserva. Sem framework web.

Fluxo de uma pergunta (é isto que você explica):
  1. Monta o CONTEXTO em tokens (dia, hora, sensor, faixas) a partir do estado (ia/contexto.py).
  2. O modelo lê o contexto + a sua frase e GERA: a intenção, a atividade provável (com probabilidade) e a resposta,
     palavra por palavra (ia/gerar.py).
  3. O servidor troca os marcadores <temp>/<umid> pelo valor medido e mostra a incerteza.

Quando NÃO usamos o modelo (e respondemos pelas regras, com origem "provisorio"): sem pasta de modelo, modelo com
erro, pergunta vazia, confiança baixa na intenção, ou geração que não terminou ou ficou sem texto.
Se a pessoa contou o que está fazendo e o modelo tem confiança, a resposta traz `atividade_relatada` e o servidor
registra a atividade no Firebase (servidor/app.py).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Callable, Mapping, Optional

from coleta import rotina as ro
from ia import contexto as c
from ia import texto as tx
from ia.gerar import Gerador
from servidor import estado as es
from servidor import memoria as mem
from servidor import respostas_regras as rr
from servidor.modelo_numpy import ModeloNumpy

logger = logging.getLogger("servidor.respostas_modelo")

ORIGEM = "modelo"
ORIGEM_CONSULTA = "consulta"  # o modelo achou que era plano, mas não havia o que guardar: o servidor consulta a rotina
PALAVRAS_DE_CONSULTA = frozenset({"rotina", "agenda", "programacao", "horario", "horarios", "dia", "completa",
                                  "toda", "tudo", "confirmar", "confirma", "fale", "fala", "mostra", "mostre", "lista"})
LIMIAR_INTENCAO = 0.35        # abaixo disso o modelo não sabe o que a pessoa quis dizer: usamos as regras
LIMIAR_RELATO = 0.60          # confiança mínima da intenção "relato" para registrar a atividade
LIMIAR_REGISTRO = 0.70        # confiança mínima da atividade para registrar
LIMIAR_AVISO_INTENCAO = 0.70  # abaixo disso a resposta avisa que a confiança na intenção é baixa
VARIAVEL_PASTA = "MODELO_DIR"
PASTA_PADRAO = Path(__file__).resolve().parents[1] / "modelo"
_COM_SENSOR = ("relato", "saudacao", "umidade", "temperatura", "luz", "ambiente", "conselho", "outro_momento")
# Uma frase que é PERGUNTA nunca é gravada como relato ("Hoje à noite tenho compromisso?" não é um aviso).
PALAVRAS_DE_PERGUNTA = frozenset({"tenho", "terei", "qual", "quais", "quando", "como", "onde", "quanto", "quantos",
                                  "amanha", "ontem", "sera", "devo", "posso", "que", "oque", "porque"})
LIMIAR_DESCONHECIDAS = 0.6    # se 60 % ou mais das palavras são desconhecidas, a pergunta está fora do assunto
# Com quase tudo desconhecido, as regras só valem se acharem um ASSUNTO da Aura (sensor ou rotina). "Conselho" casa
# palavras soltas como "fazer" e "posso" ("como fazer pão de queijo"): sozinho, isso não diz o assunto -> recusa.
INTENCOES_FRACAS_DAS_REGRAS = frozenset({"conselho"})


def eh_pergunta(fala) -> bool:
    """`fala` pode ser o texto cru ou a lista de tokens de tx.tokens_usuario."""
    if isinstance(fala, str):
        fala = tx.tokens_usuario(fala)
    fala = list(fala or ())
    return bool(fala) and (tx.PERGUNTA in fala or any(p in PALAVRAS_DE_PERGUNTA for p in fala[:3]))

_MOSTRA_ATIVIDADE = ("relato", "saudacao", "rotina")
ResponderFn = Callable[[str, dict, dict], dict]


def _texto_incerteza(ger, usou_sensor: bool) -> str:
    partes = ["Protótipo em calibração: pode errar."]
    if ger.prob_intencao < LIMIAR_AVISO_INTENCAO:
        partes.append(f"Não tenho certeza de ter entendido a pergunta (confiança {round(100 * ger.prob_intencao)} %).")
    if ger.intencao in _MOSTRA_ATIVIDADE:
        partes.append(f"Atividade estimada: {rr.nome_atividade(ger.atividade)} "
                      f"(confiança {round(100 * ger.prob_atividade)} %).")
    if usou_sensor:
        partes.append(f"DHT11: erro típico de ±{es.INCERTEZA_SENSOR['temp_c']:g} °C e "
                      f"±{es.INCERTEZA_SENSOR['umid_pct']:g} % de umidade.")
    return " ".join(partes)


def _hoje(estado: dict):
    """Data local de hoje que o servidor pôs no estado (ou a de agora, nos testes antigos)."""
    from datetime import date, datetime
    try:
        return date.fromisoformat(estado.get("hoje"))
    except (TypeError, ValueError):
        return datetime.now(ro.FUSO_LOCAL).date()


def _consulta_de_reserva(ger, fala, texto: str, estado: dict, hoje) -> Optional[dict]:
    """O modelo disse "plano", mas a ficha não tem O QUE guardar ("Fale a rotina de hoje" -> o que = "hoje").

    Se a frase é pergunta ou fala de rotina/agenda, quase sempre a pessoa queria CONSULTAR o dia: o servidor responde
    pela rotina cadastrada + memória, e diz que foi ele (origem "consulta"), não o texto gerado pelo modelo."""
    if not (eh_pergunta(fala) or PALAVRAS_DE_CONSULTA & set(fala)):
        return None
    tempo = [t for t in ger.ficha if t.startswith(("f_dia_", "f_h_", "f_per_"))]
    if not any(t.startswith("f_dia_") for t in tempo):
        tempo = ["f_dia_hoje"] + tempo
    info = mem.consulta("semana", tempo, texto, estado.get("memoria"), estado.get("semana_rotina"), hoje,
                        rr.nome_atividade)
    if info is None:
        return None
    return {"resposta": f"Pelo que eu sei, {info}.", "origem_resposta": ORIGEM_CONSULTA,
            "incerteza": "Montado pelo servidor a partir da rotina cadastrada: o modelo entendeu como plano, mas a frase "
                         f"não tinha o que guardar (confiança do modelo {round(100 * ger.prob_intencao)} %).",
            "intencao": "semana", "intencao_do_modelo": ger.intencao,
            "confianca_intencao": round(ger.prob_intencao, 2)}


def criar_responder(modelo: ModeloNumpy, vocab, fallback: ResponderFn = rr.responder,
                    semente: Optional[int] = None) -> ResponderFn:
    """Função `responder(texto, estado, cfg)` com a mesma forma de resposta de rr.responder."""
    gerador = Gerador(vocab, modelo.notas)

    def responder(texto, estado: dict, cfg: dict) -> dict:
        fala = tx.tokens_usuario(texto)
        if not fala:
            return fallback(texto, estado, cfg)
        palavras = tx.palavras_de_assunto(fala)        # sem "o", "que", "de"... e sem o "?"
        if len(palavras) >= 2 and sum(p not in vocab.stoi for p in palavras) / len(palavras) >= LIMIAR_DESCONHECIDAS:
            pelas_regras = fallback(texto, estado, cfg)      # quase tudo desconhecido: rede de segurança das regras
            if pelas_regras.get("intencao") in INTENCOES_FRACAS_DAS_REGRAS:
                return rr.recusar()
            return pelas_regras
        try:
            ctx = c.contexto_de_estado(estado, cfg)
            disponiveis = set(ctx.valores) | {c.MARCADOR_EVENTO, c.MARCADOR_FATO, c.MARCADOR_INFO}   # vêm da memória
            ger = gerador.gerar(ctx.tokens, fala, disponiveis, semente=semente)
            if ger.prob_intencao < LIMIAR_INTENCAO or not ger.terminou or not ger.resposta:
                return fallback(texto, estado, cfg)
            valores, extra = dict(ctx.valores), {}
            if ger.intencao in ("plano", "ensinar"):              # a pessoa contou algo: propor guardar
                hoje = _hoje(estado)
                prop = mem.proposta(ger.intencao, ger.ficha, texto, hoje, int(estado.get("agora_ts") or 0))
                if prop is None:
                    consulta = _consulta_de_reserva(ger, fala, texto, estado, hoje)
                    return consulta if consulta is not None else fallback(texto, estado, cfg)
                valores[c.MARCADOR_EVENTO if ger.intencao == "plano" else c.MARCADOR_FATO] = mem.formatar(prop, hoje)
                extra["memoria_proposta"] = prop
            elif ger.intencao in ("semana", "perguntar_fato"):   # a pessoa perguntou: consultar a memória
                info = mem.consulta(ger.intencao, ger.ficha, texto, estado.get("memoria"),
                                    estado.get("semana_rotina"), _hoje(estado), rr.nome_atividade)
                if info is None:
                    extra["resposta_fixa"] = mem.NAO_SEI
                else:
                    valores[c.MARCADOR_INFO] = info
            if "resposta_fixa" in extra:
                resposta = extra.pop("resposta_fixa")
            else:
                resposta = tx.substituir_marcadores(tx.juntar_resposta(ger.resposta), valores)
        except (ValueError, KeyError):
            return fallback(texto, estado, cfg)
        except Exception:                      # nunca derrubar a conversa por causa do modelo
            logger.exception("falha inesperada no modelo; usando as regras")
            return fallback(texto, estado, cfg)
        usou_sensor = ctx.sensor != "s_nd" and ger.intencao in _COM_SENSOR
        saida = {"resposta": resposta, "origem_resposta": ORIGEM, "incerteza": _texto_incerteza(ger, usou_sensor),
                 "intencao": ger.intencao, "atividade_estimada": ger.atividade,
                 "confianca_atividade": round(ger.prob_atividade, 2), "confianca_intencao": round(ger.prob_intencao, 2)}
        saida.update(extra)
        if ger.ficha:
            saida["ficha"] = list(ger.ficha)
        if (ger.intencao == "relato" and ger.prob_intencao >= LIMIAR_RELATO and ger.prob_atividade >= LIMIAR_REGISTRO
                and ger.atividade != "livre" and not eh_pergunta(fala)):
            saida["atividade_relatada"] = ger.atividade
        return saida

    return responder


class ResponderPadrao:
    """Carrega o modelo na PRIMEIRA pergunta (nada é lido ao importar). Sem modelo utilizável, usa as regras."""

    def __init__(self, pasta=None, env: Optional[Mapping[str, str]] = None, fallback: ResponderFn = rr.responder,
                 semente: Optional[int] = None) -> None:
        self._env = os.environ if env is None else env
        self._pasta = pasta
        self._fallback = fallback
        self._semente = semente
        self._responder: Optional[ResponderFn] = None
        self._trava = threading.Lock()
        self.motivo_sem_modelo: Optional[str] = None

    def _pasta_do_modelo(self) -> Path:
        return Path(self._pasta or self._env.get(VARIAVEL_PASTA) or PASTA_PADRAO)

    def _obter(self) -> ResponderFn:
        if self._responder is not None:
            return self._responder
        with self._trava:
            if self._responder is None:
                try:
                    modelo, vocab, _config = ModeloNumpy.carregar(self._pasta_do_modelo())
                    self._responder = criar_responder(modelo, vocab, self._fallback, self._semente)
                except Exception as e:      # carregar é a fronteira: qualquer falha aqui vira 'usa as regras'
                    self.motivo_sem_modelo = f"{type(e).__name__}"
                    logger.warning("modelo indisponível (%s); usando respostas por regras", self.motivo_sem_modelo)
                    self._responder = self._fallback
        return self._responder

    def __call__(self, texto, estado: dict, cfg: dict) -> dict:
        return self._obter()(texto, estado, cfg)
