"""Baixa as leituras do ESP32 (Firebase Realtime Database) para um CSV local.

Uso (na pasta do projeto):
    python -m coleta.baixar_firebase

O script pede a chave de API da web, o e-mail e a senha do usuário do ESP32 (ou lê as variáveis de
ambiente FIREBASE_API_KEY, FIREBASE_EMAIL e FIREBASE_SENHA). Nada disso é gravado em arquivo.
Cada execução baixa só o que chegou depois da última leitura do CSV (download incremental).

Organização:
  - Parte 1: lógica de dados pura (validar, mesclar, achar buracos, converter fuso, ler/gravar CSV).
             Não faz rede nem lê variáveis de ambiente; é a parte coberta pelos testes.
  - Parte 2: camada fina de rede (login REST e leitura paginada). Recebe a função `http` por
             parâmetro, então os testes usam uma versão simulada e não precisam de internet.

Os dados são gravados em UTC (ts_utc) e a hora local (UTC-3, Fortaleza) é só uma coluna de conferência.
Valores faltantes NÃO são preenchidos aqui: buracos de tempo são apenas sinalizados.
"""
from __future__ import annotations

import argparse
import csv
import getpass
import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, Iterable, List, Optional, Tuple

# Fortaleza não tem horário de verão: um deslocamento fixo evita depender do pacote tzdata no Windows.
FUSO_LOCAL = timezone(timedelta(hours=-3), "UTC-3")
HOST_PADRAO = "will-ia-680e0-default-rtdb.firebaseio.com"
CAMINHO_PADRAO = "data/raw/leituras.csv"

TS_MINIMO = 1_700_000_000          # mesma regra do firmware: abaixo disso o relógio do ESP32 não estava certo
TEMP_MIN, TEMP_MAX = -20.0, 70.0   # mesmos limites do firmware (leitura_valida)
UMID_MIN, UMID_MAX = 0.0, 100.0
LDR_MIN, LDR_MAX = 0, 4095         # ADC de 12 bits
BURACO_S = 90                      # a coleta é de 1 por minuto: mais que isso entre duas leituras é buraco
PAGINA = 5000                      # leituras por requisição (limita memória e tráfego)
CAMINHO_ATIVIDADES = "data/raw/atividades.csv"
CAMINHO_CONVERSAS = "data/raw/conversas.jsonl"      # frases CONFIRMADAS na conversa (memória da Aura)
COLUNAS_ATIVIDADES = ("ts_utc", "atividade")
_NOME_ATIVIDADE = re.compile(r"^[a-z0-9_]{1,40}$")
COLUNAS = ("ts_utc", "data_hora_local", "temp_c", "umid_pct", "ldr")
_CAMPOS = ("ts", "temp_c", "umid_pct", "ldr")


@dataclass(frozen=True)
class Leitura:
    ts: int          # segundos desde 1970, em UTC
    temp_c: float
    umid_pct: float
    ldr: int         # 0..4095; mais luz = número maior (a inversão já é feita no firmware)


class ErroFirebase(Exception):
    """Falha de rede, login ou leitura. A mensagem nunca inclui token, senha ou URL."""


# ======================================================================================
# Parte 1: lógica de dados (pura)
# ======================================================================================
def _numero(valor) -> Optional[float]:
    """Número finito de verdade (bool e texto não contam). None se não for."""
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return None
    if not math.isfinite(valor):
        return None
    return float(valor)


def parse_leituras(dados) -> Tuple[List[Leitura], Dict[str, int]]:
    """Converte o JSON de /leituras em objetos Leitura, descartando o que for inválido.

    Devolve (leituras ordenadas por ts, contagem de rejeitadas por motivo).
    `dados` é o dicionário {"<ts>": {"ts":..,"temp_c":..,"umid_pct":..,"ldr":..}} ou None (pasta vazia).
    """
    rejeitadas: Dict[str, int] = {}

    def rejeitar(motivo: str) -> None:
        rejeitadas[motivo] = rejeitadas.get(motivo, 0) + 1

    if not dados:
        return [], rejeitadas
    if not isinstance(dados, dict):
        rejeitar("formato")
        return [], rejeitadas

    leituras: List[Leitura] = []
    for chave, valor in dados.items():
        if not isinstance(valor, dict):
            rejeitar("formato")
            continue
        if not (isinstance(chave, str) and chave.isascii() and chave.isdigit()):
            rejeitar("chave_invalida")
            continue
        if any(c not in valor for c in _CAMPOS):
            rejeitar("campo_ausente")
            continue
        ts, temp, umid, ldr = (_numero(valor[c]) for c in _CAMPOS)
        if any(x is None for x in (ts, temp, umid, ldr)):
            rejeitar("tipo")
            continue
        if ts != int(ts) or ldr != int(ldr):
            rejeitar("tipo")
            continue
        ts, ldr = int(ts), int(ldr)
        if int(chave) != ts:
            rejeitar("ts_diferente_da_chave")
            continue
        if ts < TS_MINIMO:
            rejeitar("ts_invalido")
            continue
        if not (TEMP_MIN <= temp <= TEMP_MAX and UMID_MIN <= umid <= UMID_MAX and LDR_MIN <= ldr <= LDR_MAX):
            rejeitar("fora_de_faixa")
            continue
        leituras.append(Leitura(ts, temp, umid, ldr))
    leituras.sort(key=lambda l: l.ts)
    return leituras, rejeitadas


def mesclar(existentes: Iterable[Leitura], novas: Iterable[Leitura]) -> List[Leitura]:
    """Junta as listas sem duplicar ts. Se o ts já existe, o valor já salvo é mantido (dado não é reescrito)."""
    por_ts = {l.ts: l for l in novas}
    por_ts.update({l.ts: l for l in existentes})
    return [por_ts[ts] for ts in sorted(por_ts)]


def ultimo_ts(leituras: Iterable[Leitura]) -> Optional[int]:
    return max((l.ts for l in leituras), default=None)


def ts_para_local(ts: int) -> str:
    """'2023-11-14 19:13:20' para o ts em UTC convertido para UTC-3."""
    return datetime.fromtimestamp(ts, tz=FUSO_LOCAL).strftime("%Y-%m-%d %H:%M:%S")


def encontrar_buracos(leituras: Iterable[Leitura], limite_s: int = BURACO_S) -> List[Tuple[int, int, int]]:
    """Intervalos (ts_antes, ts_depois, duracao_s) em que duas leituras seguidas distam mais que `limite_s`."""
    ordenadas = sorted(leituras, key=lambda l: l.ts)
    buracos = []
    for anterior, atual in zip(ordenadas, ordenadas[1:]):
        dif = atual.ts - anterior.ts
        if dif > limite_s:
            buracos.append((anterior.ts, atual.ts, dif))
    return buracos


def ler_csv(caminho: str) -> List[Leitura]:
    """Lê o CSV salvo. Arquivo inexistente = lista vazia. Arquivo estragado levanta ValueError com a linha."""
    if not os.path.exists(caminho):
        return []
    leituras: List[Leitura] = []
    with open(caminho, newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        if tuple(leitor.fieldnames or ()) != COLUNAS:
            raise ValueError(f"{caminho}: cabeçalho inesperado {leitor.fieldnames}, esperado {list(COLUNAS)}")
        for linha in leitor:
            try:
                leituras.append(Leitura(int(linha["ts_utc"]), float(linha["temp_c"]),
                                        float(linha["umid_pct"]), int(linha["ldr"])))
            except (TypeError, ValueError):
                raise ValueError(f"{caminho}: linha {leitor.line_num} inválida: {linha}") from None
    return sorted(leituras, key=lambda l: l.ts)


def escrever_csv(caminho: str, leituras: Iterable[Leitura]) -> None:
    """Grava o CSV inteiro de forma segura: escreve num temporário e troca, para não deixar arquivo pela metade."""
    pasta = os.path.dirname(caminho)
    if pasta:
        os.makedirs(pasta, exist_ok=True)
    temporario = caminho + ".tmp"
    with open(temporario, "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(COLUNAS)
        for l in sorted(leituras, key=lambda x: x.ts):
            escritor.writerow([l.ts, ts_para_local(l.ts), f"{l.temp_c:.1f}", f"{l.umid_pct:.1f}", l.ldr])
    os.replace(temporario, caminho)


# ---------- relatos de atividade (o que a pessoa disse que estava fazendo) ----------
Aviso = Tuple[int, str]     # (ts_utc, atividade)


def parse_atividades(dados) -> Tuple[List[Aviso], int]:
    """/atividades/<ts_utc> = {"atividade": "academia"}. Devolve (avisos ordenados, quantos foram descartados).

    Chave que não é um ts plausível ou nome fora de [a-z0-9_]{1,40} é descartado, nunca derruba os outros.
    """
    if not dados:
        return [], 0
    if not isinstance(dados, dict):
        raise ErroFirebase("resposta inesperada do Firebase ao ler /atividades")
    avisos: List[Aviso] = []
    descartados = 0
    for chave, valor in dados.items():
        nome = valor.get("atividade") if isinstance(valor, dict) else None
        ok = (isinstance(chave, str) and chave.isascii() and chave.isdigit() and int(chave) >= TS_MINIMO
              and isinstance(nome, str) and _NOME_ATIVIDADE.match(nome) is not None)
        if ok:
            avisos.append((int(chave), nome))
        else:
            descartados += 1
    return sorted(avisos), descartados


def mesclar_atividades(existentes: Iterable[Aviso], novos: Iterable[Aviso]) -> List[Aviso]:
    """Une sem duplicar (um aviso por ts); o que já estava salvo é mantido."""
    por_ts = dict(existentes)
    for ts, nome in novos:
        por_ts.setdefault(ts, nome)
    return sorted(por_ts.items())


def ler_csv_atividades(caminho: str) -> List[Aviso]:
    """Arquivo inexistente = lista vazia. Arquivo estragado levanta ValueError com a linha."""
    if not os.path.exists(caminho):
        return []
    avisos: List[Aviso] = []
    with open(caminho, newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        if tuple(leitor.fieldnames or ()) != COLUNAS_ATIVIDADES:
            raise ValueError(f"{caminho}: cabeçalho inesperado {leitor.fieldnames}, esperado {list(COLUNAS_ATIVIDADES)}")
        for linha in leitor:
            try:
                nome = linha["atividade"]
                if _NOME_ATIVIDADE.match(nome) is None:
                    raise ValueError(nome)
                avisos.append((int(linha["ts_utc"]), nome))
            except (TypeError, ValueError):
                raise ValueError(f"{caminho}: linha {leitor.line_num} inválida: {linha}") from None
    return sorted(avisos)


def escrever_csv_atividades(caminho: str, avisos: Iterable[Aviso]) -> None:
    pasta = os.path.dirname(caminho)
    if pasta:
        os.makedirs(pasta, exist_ok=True)
    temporario = caminho + ".tmp"
    with open(temporario, "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(COLUNAS_ATIVIDADES)
        for ts, nome in sorted(avisos):
            escritor.writerow([ts, nome])
    os.replace(temporario, caminho)


# ======================================================================================
# Parte 2: rede (fina). `http(metodo, url, corpo, cabecalhos) -> (status, texto)`
# ======================================================================================
Http = Callable[[str, str, Optional[bytes], Optional[dict]], Tuple[int, str]]


def _http_urllib(metodo: str, url: str, corpo: Optional[bytes] = None,
                 cabecalhos: Optional[dict] = None, timeout: int = 30) -> Tuple[int, str]:
    pedido = urllib.request.Request(url, data=corpo, method=metodo, headers=cabecalhos or {})
    try:
        with urllib.request.urlopen(pedido, timeout=timeout) as resposta:
            return resposta.status, resposta.read().decode("utf-8")
    except urllib.error.HTTPError as e:   # 4xx/5xx: o corpo diz o motivo; devolvemos em vez de levantar
        return e.code, e.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        # 'from None': o erro original pode carregar a URL (que contém o token) no traceback.
        raise ErroFirebase("sem conexão com o Firebase (confira a internet)") from None


def _json_ou_nada(texto: str):
    try:
        return json.loads(texto)
    except (TypeError, ValueError):
        return None


def _motivo(dados) -> str:
    """Extrai o motivo do erro: Auth devolve {"error":{"message":..}} e o banco {"error":"Permission denied"}."""
    if isinstance(dados, dict):
        erro = dados.get("error")
        if isinstance(erro, str):
            return erro[:80]
        if isinstance(erro, dict):
            return str(erro.get("message", "?"))[:80]
    return "?"


def fazer_login(api_key: str, email: str, senha: str, http: Http = _http_urllib) -> str:
    """Login por e-mail/senha na API REST do Firebase Auth. Devolve o idToken (vale 1 hora)."""
    url = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=" + urllib.parse.quote(api_key, safe="")
    corpo = json.dumps({"email": email, "password": senha, "returnSecureToken": True}).encode("utf-8")
    status, texto = http("POST", url, corpo, {"Content-Type": "application/json"})
    dados = _json_ou_nada(texto)
    if status != 200:
        raise ErroFirebase(f"login falhou: HTTP {status} ({_motivo(dados)})")
    token = dados.get("idToken") if isinstance(dados, dict) else None
    if not token:
        raise ErroFirebase("login: a resposta veio sem idToken")
    return token


def _normalizar_host(host: str) -> str:
    return host.strip().replace("https://", "").replace("http://", "").strip("/")


def _url_leituras(host: str, token: str, inicio: int, pagina: int) -> str:
    parametros = {
        "auth": token,
        "orderBy": '"$key"',          # as chaves são os ts em segundos: ordem por chave = ordem no tempo
        "startAt": f'"{inicio}"',     # para $key o valor é texto
        "limitToFirst": str(pagina),
    }
    return f"https://{_normalizar_host(host)}/leituras.json?" + urllib.parse.urlencode(parametros, quote_via=urllib.parse.quote)


def baixar_leituras(host: str, token: str, apos_ts: Optional[int] = None, http: Http = _http_urllib,
                    pagina: int = PAGINA) -> Tuple[List[Leitura], Dict[str, int]]:
    """Baixa as leituras com ts maior que `apos_ts` (None = tudo), em páginas de até `pagina` itens."""
    inicio = 0 if apos_ts is None else apos_ts + 1
    todas: List[Leitura] = []
    rejeitadas: Dict[str, int] = {}
    while True:
        status, texto = http("GET", _url_leituras(host, token, inicio, pagina), None, None)
        dados = _json_ou_nada(texto)
        if status != 200:
            raise ErroFirebase(f"leitura falhou: HTTP {status} ({_motivo(dados)})")
        if not dados:
            break
        if not isinstance(dados, dict):
            raise ErroFirebase("resposta inesperada do Firebase ao ler /leituras")
        leituras, rej = parse_leituras(dados)
        todas.extend(leituras)
        for motivo, n in rej.items():
            rejeitadas[motivo] = rejeitadas.get(motivo, 0) + n
        chaves = [int(k) for k in dados if isinstance(k, str) and k.isascii() and k.isdigit()]
        if len(dados) < pagina or not chaves:
            break
        proximo = max(chaves) + 1
        if proximo <= inicio:   # trava de segurança: nunca andar para trás nem repetir a mesma página
            break
        inicio = proximo
    return todas, rejeitadas


def baixar_atividades(host: str, token: str, http: Http = _http_urllib) -> Tuple[List[Aviso], int]:
    """Baixa todos os relatos de /atividades (são poucos: um por vez que a pessoa conta o que está fazendo)."""
    url = f"https://{_normalizar_host(host)}/atividades.json?" + urllib.parse.urlencode({"auth": token}, quote_via=urllib.parse.quote)
    status, texto = http("GET", url, None, None)
    dados = _json_ou_nada(texto)
    if status != 200:
        raise ErroFirebase(f"leitura de /atividades falhou: HTTP {status} ({_motivo(dados)})")
    return parse_atividades(dados)


def baixar_conversas(host: str, token: str, http: Http = _http_urllib) -> List[dict]:
    """Frases que a pessoa CONFIRMOU na conversa (/conversas): viram exemplos de treino de verdade."""
    url = f"https://{_normalizar_host(host)}/conversas.json?" + urllib.parse.urlencode({"auth": token}, quote_via=urllib.parse.quote)
    status, texto = http("GET", url, None, None)
    dados = _json_ou_nada(texto)
    if status != 200:
        raise ErroFirebase(f"leitura de /conversas falhou: HTTP {status} ({_motivo(dados)})")
    itens = [v for _, v in sorted((dados or {}).items())] if isinstance(dados, dict) else []
    return [v for v in itens if isinstance(v, dict) and isinstance(v.get("fala"), str) and isinstance(v.get("ficha"), list)]


# ======================================================================================
# Linha de comando
# ======================================================================================
def _pedir(nome_env: str, rotulo: str, secreto: bool = False) -> str:
    valor = os.environ.get(nome_env, "").strip()
    if valor:
        return valor
    valor = getpass.getpass(rotulo + ": ") if secreto else input(rotulo + ": ")
    return valor.strip()


def _resumo(todas: List[Leitura], novas_n: int, rejeitadas: Dict[str, int]) -> None:
    print(f"Novas leituras salvas: {novas_n} | total no CSV: {len(todas)}")
    if todas:
        print(f"Período (UTC-3): {ts_para_local(todas[0].ts)}  até  {ts_para_local(todas[-1].ts)}")
    if rejeitadas:
        detalhe = ", ".join(f"{m}={n}" for m, n in sorted(rejeitadas.items()))
        print(f"Descartadas por serem inválidas: {detalhe}")
    buracos = encontrar_buracos(todas)
    if buracos:
        maiores = sorted(buracos, key=lambda b: b[2], reverse=True)[:5]
        print(f"Buracos de tempo (> {BURACO_S} s entre leituras): {len(buracos)}. Os maiores:")
        for ini, fim, dur in maiores:
            print(f"  {ts_para_local(ini)} -> {ts_para_local(fim)}  ({dur // 60} min {dur % 60} s)")
    else:
        print("Sem buracos de tempo.")


def principal(argv: Optional[List[str]] = None, http: Http = _http_urllib) -> int:
    ap = argparse.ArgumentParser(description="Baixa as leituras do Firebase para um CSV (incremental).")
    ap.add_argument("--saida", default=CAMINHO_PADRAO, help=f"CSV de destino (padrão: {CAMINHO_PADRAO})")
    ap.add_argument("--host", default=os.environ.get("FIREBASE_HOST", HOST_PADRAO), help="host do Realtime Database")
    ap.add_argument("--saida-atividades", default=CAMINHO_ATIVIDADES,
                    help=f"CSV dos relatos de atividade (padrão: {CAMINHO_ATIVIDADES})")
    ap.add_argument("--completo", action="store_true",
                    help="baixa tudo de novo e mescla com o CSV (o que já está no CSV é mantido)")
    args = ap.parse_args(argv)

    try:
        api_key = _pedir("FIREBASE_API_KEY", "Chave de API da web")
        email = _pedir("FIREBASE_EMAIL", "E-mail do usuário do ESP32")
        senha = _pedir("FIREBASE_SENHA", "Senha do usuário do ESP32 (não aparece na tela)", secreto=True)
        existentes = ler_csv(args.saida)
        avisos_salvos = ler_csv_atividades(args.saida_atividades)
        apos = None if args.completo else ultimo_ts(existentes)
        token = fazer_login(api_key, email, senha, http)
        novas, rejeitadas = baixar_leituras(args.host, token, apos, http)
    except (ErroFirebase, ValueError) as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("Cancelado.", file=sys.stderr)
        return 1

    todas = mesclar(existentes, novas)
    novas_n = len(todas) - len(existentes)
    escrever_csv(args.saida, todas)
    _resumo(todas, novas_n, rejeitadas)

    # Os relatos são um extra para o treino: se falharem (ex.: regra do banco), as leituras já estão salvas.
    try:
        novos_avisos, descartados = baixar_atividades(args.host, token, http)
    except ErroFirebase as e:
        print(f"AVISO: não consegui baixar os relatos de atividade ({e}). O treino segue só com a rotina.", file=sys.stderr)
        return 0
    avisos = mesclar_atividades(avisos_salvos, novos_avisos)
    escrever_csv_atividades(args.saida_atividades, avisos)
    print(f"Relatos de atividade: {len(avisos)} no total ({len(avisos) - len(avisos_salvos)} novos"
          + (f", {descartados} descartados" if descartados else "") + f") em {args.saida_atividades}.")
    try:
        conversas = baixar_conversas(args.host, token, http)
    except ErroFirebase as e:
        print(f"AVISO: não consegui baixar as conversas confirmadas ({e}).", file=sys.stderr)
        return 0
    caminho = os.path.join(os.path.dirname(args.saida_atividades) or ".", os.path.basename(CAMINHO_CONVERSAS))
    with open(caminho, "w", encoding="utf-8", newline="\n") as f:
        for item in conversas:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Conversas confirmadas (memória): {len(conversas)} em {caminho}.")
    return 0


if __name__ == "__main__":
    sys.exit(principal())
