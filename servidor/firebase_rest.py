"""Cliente do Firebase Realtime Database para o servidor: login, última leitura e avisos de atividade.

Só biblioteca padrão. O HTTP e o relógio são injetáveis: os testes não usam rede nem esperam o tempo passar.
Reaproveita de coleta/baixar_firebase.py: fazer_login, parse_leituras, Leitura, ErroFirebase e o HTTP urllib.

Dados no Firebase (além de /leituras, que o ESP32 grava):
    /atividades/<ts_utc_em_segundos> = {"atividade": "academia"}
O ts é o relógio do SERVIDOR, não o do celular: um celular com a hora errada não bagunça a rotina.
Dois avisos no mesmo segundo se sobrescrevem (vale o último).

Segredos: API key, e-mail, senha e token nunca entram em mensagem de erro nem em repr().

Regra do 401: o banco responde 401 tanto para token vencido quanto para "Permission denied". Em qualquer 401 o
cliente faz UM novo login e repete o pedido uma vez; se continuar 401, levanta ErroFirebase (sem laço infinito).
O token vale 1 hora; renovamos com 50 minutos para não depender do 401.

Não há trava de concorrência: se duas requisições renovarem o token ao mesmo tempo, o pior caso é um login a mais.
"""
from __future__ import annotations

import functools
import json
import os
import re
import time
import urllib.parse
from typing import Callable, Iterable, List, Mapping, Optional, Tuple

from coleta.baixar_firebase import (
    HOST_PADRAO,
    TS_MINIMO,
    ErroFirebase,
    Http,
    Leitura,
    _http_urllib,
    _json_ou_nada,
    _motivo,
    _normalizar_host,
    fazer_login,
    parse_leituras,
)

TIMEOUT_S = 8                 # por pedido: a página desiste de /estado com 8 s, não adianta esperar mais
VALIDADE_TOKEN_S = 50 * 60    # o token do Firebase vale 60 min
ULTIMAS_N = 5                 # quantas leituras pedir para achar a mais nova que seja válida
MAX_AVISOS = 50               # teto de avisos por consulta (limita tráfego e memória)
MAX_AVISOS_PAINEL = 500       # o painel olha uma semana inteira de avisos
MAX_HISTORICO = 12_000        # leituras por consulta do painel (~1 a cada 2 min: 7 dias = ~5 mil, ~350 KB)
VARIAVEIS_AMBIENTE = ("FIREBASE_API_KEY", "FIREBASE_EMAIL", "FIREBASE_SENHA")
_SLUG = re.compile(r"[a-z0-9_]{1,40}")


def _json(texto: str):
    """JSON estrito: 'null' vira None (pasta vazia), mas texto que não é JSON levanta erro."""
    try:
        return json.loads(texto)
    except (TypeError, ValueError):
        raise ErroFirebase("o Firebase devolveu uma resposta que não é JSON") from None


class ClienteFirebase:
    def __init__(
        self,
        api_key: str,
        email: str,
        senha: str,
        host: str = HOST_PADRAO,
        http: Optional[Http] = None,
        relogio: Callable[[], float] = time.time,
    ) -> None:
        faltando = [
            nome
            for nome, valor in (("api_key", api_key), ("email", email), ("senha", senha), ("host", host))
            if not (isinstance(valor, str) and valor.strip())
        ]
        if faltando:
            raise ValueError("faltam dados do Firebase: " + ", ".join(faltando))
        self._api_key = api_key.strip()
        self._email = email.strip()
        self._senha = senha.rstrip("\r\n")   # colar a senha numa variável de ambiente costuma trazer quebra de linha
        self._host = _normalizar_host(host)
        self._http: Http = http if http is not None else functools.partial(_http_urllib, timeout=TIMEOUT_S)
        self._relogio = relogio
        self._token: Optional[str] = None
        self._token_em = 0.0

    @classmethod
    def de_ambiente(
        cls,
        env: Optional[Mapping[str, str]] = None,
        http: Optional[Http] = None,
        relogio: Callable[[], float] = time.time,
    ) -> "ClienteFirebase":
        """Lê FIREBASE_API_KEY, FIREBASE_EMAIL, FIREBASE_SENHA e, se existir, FIREBASE_HOST."""
        env = os.environ if env is None else env
        faltando = [n for n in VARIAVEIS_AMBIENTE if not str(env.get(n) or "").strip()]
        if faltando:
            raise ValueError("variáveis de ambiente ausentes: " + ", ".join(faltando))
        host = str(env.get("FIREBASE_HOST") or "").strip() or HOST_PADRAO
        return cls(env["FIREBASE_API_KEY"], env["FIREBASE_EMAIL"], env["FIREBASE_SENHA"], host, http, relogio)

    def __repr__(self) -> str:
        return f"ClienteFirebase(host={self._host!r})"

    # ----------------------------------------------------------------------------------
    # Token e pedidos
    # ----------------------------------------------------------------------------------
    def _renovar(self) -> str:
        self._token = None   # se o login falhar, não ficamos com um token velho achando que vale
        token = fazer_login(self._api_key, self._email, self._senha, self._http)
        self._token, self._token_em = token, self._relogio()
        return token

    def _token_valido(self) -> str:
        agora = self._relogio()
        idade = agora - self._token_em
        if self._token is None or idade >= VALIDADE_TOKEN_S or idade < 0:   # idade < 0: o relógio andou para trás
            return self._renovar()
        return self._token

    def _url(self, caminho: str, token: str, parametros: Mapping[str, str]) -> str:
        consulta = urllib.parse.urlencode({"auth": token, **parametros}, quote_via=urllib.parse.quote)
        return f"https://{self._host}/{caminho}.json?{consulta}"

    def _requisitar(self, metodo: str, caminho: str, parametros: Mapping[str, str], corpo, operacao: str):
        dados_corpo = None if corpo is None else json.dumps(corpo).encode("utf-8")
        cabecalhos = None if corpo is None else {"Content-Type": "application/json"}
        status, texto = self._http(metodo, self._url(caminho, self._token_valido(), parametros), dados_corpo, cabecalhos)
        if status == 401:
            status, texto = self._http(metodo, self._url(caminho, self._renovar(), parametros), dados_corpo, cabecalhos)
        if status != 200:
            raise ErroFirebase(f"{operacao} falhou: HTTP {status} ({_motivo(_json_ou_nada(texto))})")
        return _json(texto)

    # ----------------------------------------------------------------------------------
    # Operações
    # ----------------------------------------------------------------------------------
    def ultima_leitura(self, quantas: int = ULTIMAS_N) -> Optional[Leitura]:
        """A leitura válida mais recente, ou None se o banco está vazio (ou nenhuma das últimas é válida).

        Pede as `quantas` últimas em vez de só 1: uma leitura estragada no topo não esconde as boas.
        """
        if isinstance(quantas, bool) or not isinstance(quantas, int) or not 1 <= quantas <= 100:
            raise ValueError("quantas precisa ser um inteiro de 1 a 100")
        dados = self._requisitar("GET", "leituras", {"orderBy": '"$key"', "limitToLast": str(quantas)}, None, "leitura")
        if dados is None:
            return None
        if not isinstance(dados, dict):
            raise ErroFirebase("resposta inesperada do Firebase ao ler /leituras")
        leituras, _rejeitadas = parse_leituras(dados)
        return leituras[-1] if leituras else None

    def leituras_desde(self, desde_ts: int, limite: int = MAX_HISTORICO) -> List[Leitura]:
        """Leituras válidas com ts >= desde_ts, em ordem de tempo (para o painel). Até `limite` das mais novas.

        A chave de /leituras é o próprio ts, então `orderBy=$key` + `startAt` filtra no Firebase e só a janela
        pedida trafega. Leituras estragadas são descartadas pelo mesmo parse_leituras da coleta.
        """
        if isinstance(desde_ts, bool) or not isinstance(desde_ts, int) or desde_ts < 0:
            raise ValueError("desde_ts precisa ser um inteiro >= 0 (segundos desde 1970)")
        if isinstance(limite, bool) or not isinstance(limite, int) or not 1 <= limite <= MAX_HISTORICO:
            raise ValueError(f"limite precisa ser um inteiro de 1 a {MAX_HISTORICO}")
        parametros = {"orderBy": '"$key"', "startAt": f'"{desde_ts}"', "limitToLast": str(limite)}
        dados = self._requisitar("GET", "leituras", parametros, None, "histórico")
        if dados is None:
            return []
        if not isinstance(dados, dict):
            raise ErroFirebase("resposta inesperada do Firebase ao ler o histórico de /leituras")
        leituras, _rejeitadas = parse_leituras(dados)
        return [x for x in leituras if x.ts >= desde_ts]

    def avisos_recentes(self, desde_ts: int, validas: Optional[Iterable[str]] = None,
                        limite: int = MAX_AVISOS) -> List[Tuple[int, str]]:
        """Avisos de atividade com ts >= desde_ts, como [(ts, atividade)] em ordem de tempo.

        Entradas malformadas (chave que não é número, ts absurdo, nome fora do padrão ou, se `validas` foi
        dada, fora dela) são ignoradas em silêncio: um aviso estragado não pode derrubar o /estado.
        """
        if isinstance(desde_ts, bool) or not isinstance(desde_ts, int) or desde_ts < 0:
            raise ValueError("desde_ts precisa ser um inteiro >= 0 (segundos desde 1970)")
        if isinstance(limite, bool) or not isinstance(limite, int) or not 1 <= limite <= MAX_AVISOS_PAINEL:
            raise ValueError(f"limite precisa ser um inteiro de 1 a {MAX_AVISOS_PAINEL}")
        parametros = {"orderBy": '"$key"', "startAt": f'"{desde_ts}"', "limitToLast": str(limite)}
        dados = self._requisitar("GET", "atividades", parametros, None, "avisos")
        if dados is None:
            return []
        if not isinstance(dados, dict):
            raise ErroFirebase("resposta inesperada do Firebase ao ler /atividades")
        permitidas = None if validas is None else set(validas)
        avisos: List[Tuple[int, str]] = []
        for chave, valor in dados.items():
            if not (isinstance(chave, str) and chave.isascii() and chave.isdigit() and isinstance(valor, dict)):
                continue
            ts, nome = int(chave), valor.get("atividade")
            if ts < TS_MINIMO or ts < desde_ts:
                continue
            if not isinstance(nome, str) or not _SLUG.fullmatch(nome):
                continue
            if permitidas is not None and nome not in permitidas:
                continue
            avisos.append((ts, nome))
        avisos.sort()
        return avisos

    def registrar_atividade(self, atividade: str, validas: Iterable[str]) -> int:
        """Grava um aviso com o relógio do servidor e devolve o ts. ValueError se o nome não for aceito."""
        if not isinstance(atividade, str) or atividade not in set(validas) or not _SLUG.fullmatch(atividade):
            raise ValueError(f"atividade desconhecida: {str(atividade)[:40]!r}")
        ts = int(self._relogio())
        if ts < TS_MINIMO:
            raise ErroFirebase("o relógio do servidor está errado; o aviso não foi gravado")
        dados = self._requisitar("PUT", f"atividades/{ts}", {}, {"atividade": atividade}, "gravação")
        if not isinstance(dados, dict) or dados.get("atividade") != atividade:
            raise ErroFirebase("o Firebase não confirmou a gravação do aviso")
        return ts

    # ----------------------------------------------------------------------------------
    # Memória da Aura (versão 3)
    # ----------------------------------------------------------------------------------
    def ler_memoria(self) -> dict:
        """Tudo o que a pessoa ensinou ou planejou: {"eventos": {...}, "professores": {...}, "aulas": {...}}."""
        dados = self._requisitar("GET", "memoria", {}, None, "memória")
        if dados is None:
            return {}
        if not isinstance(dados, dict):
            raise ErroFirebase("resposta inesperada do Firebase ao ler /memoria")
        return {k: v for k, v in dados.items() if k in ("eventos", "professores", "aulas") and isinstance(v, dict)}

    def gravar_memoria(self, tipo: str, item: dict) -> str:
        """Acrescenta um item (já validado) em /memoria/<tipo> e devolve a chave criada pelo Firebase."""
        if tipo not in ("eventos", "professores", "aulas") or not isinstance(item, dict):
            raise ValueError("tipo de memória inválido")
        dados = self._requisitar("POST", f"memoria/{tipo}", {}, {**item, "criado_ts": int(self._relogio())}, "gravação")
        if not isinstance(dados, dict) or not isinstance(dados.get("name"), str):
            raise ErroFirebase("o Firebase não confirmou a gravação da memória")
        return dados["name"]

    def registrar_conversa(self, registro: dict) -> None:
        """Guarda uma conversa CONFIRMADA pela pessoa (/conversas): vira exemplo no próximo treino."""
        self._requisitar("POST", "conversas", {}, {**registro, "ts": int(self._relogio())}, "gravação")

    def ler_conversas(self, limite: int = 500) -> List[dict]:
        dados = self._requisitar("GET", "conversas", {"orderBy": '"$key"', "limitToLast": str(limite)}, None, "conversas")
        return [v for v in (dados or {}).values() if isinstance(v, dict)] if isinstance(dados, dict) else []
