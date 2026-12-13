"""Treino do Transformer pequeno, na CPU. Uso (na pasta do projeto):

    python -m ia.treinar                      # lê data/raw/leituras.csv e grava a pasta modelo/
    python -m ia.treinar --passos 300         # teste rápido

Passo a passo (é isto que você explica):
  1. Lê as leituras reais e monta o texto de treino (ia/gerador_corpus.py), dividido por TEMPO.
  2. Cria o vocabulário SÓ com o conjunto de treino e transforma tudo em números.
  3. Repete milhares de vezes:  forward (o modelo prevê) -> loss (mede o erro) -> backward (quem errou) -> step (corrige).
  4. A cada 200 passos mede o erro na VALIDAÇÃO e guarda a melhor versão (parada antecipada contra decorar).
  5. No fim mede UMA vez no TESTE (que ficou congelado) e compara com baselines simples.
  6. Grava os pesos em .npz (o servidor roda sem PyTorch), o vocabulário e o relatório.

A perda só conta a SAÍDA do modelo (intenção, atividade e resposta); o contexto sempre vem pronto.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

from coleta import rotina as ro
from ia import contexto as c
from ia import gerador_corpus as gc
from ia import modelo as mdl
from ia import sequencia as sq
from ia import texto as tx
from ia.gerar import Gerador
from ia.vocab import Vocabulario, construir_vocabulario

PASTA_PADRAO = "modelo"
VERSAO_MODELO = c.VERSAO_FORMATO
AVISO_PROTOTIPO = ("Protótipo de estudante em calibração. O texto de treino vem de uma gramática escrita pelos autores; "
                   "as faixas do sensor vêm das leituras do ESP32 ou, sem elas, de leituras simuladas (ver o manifesto "
                   "do conjunto); o modelo não foi validado por especialista.")


# ======================================================================================
# Dados -> tensores
# ======================================================================================
def codificar_conjunto(exemplos: Sequence[gc.Exemplo], vocab: Vocabulario) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(ids, mascara, inicios).  ids: (N, L) long com <pad> no fim; mascara: (N, L) 1.0 onde o token é SAÍDA do modelo;
    inicios: (N,) índice do primeiro token de saída (a intenção)."""
    if not exemplos:
        raise ValueError("conjunto sem exemplos")
    sequencias = [e.sequencia() for e in exemplos]
    L = max(len(s) for s, _ in sequencias)
    ids = torch.full((len(sequencias), L), vocab.pad, dtype=torch.long)
    mascara = torch.zeros((len(sequencias), L), dtype=torch.float32)
    inicios = torch.zeros(len(sequencias), dtype=torch.long)
    for i, (seq, ini) in enumerate(sequencias):
        ids[i, :len(seq)] = torch.tensor(vocab.codificar(seq), dtype=torch.long)
        mascara[i, ini:len(seq)] = 1.0
        inicios[i] = ini
    return ids, mascara, inicios


def lr_no_passo(passo: int, passos: int, lr: float, aquecimento: int = 100, piso: float = 0.1) -> float:
    """Aquecimento linear e depois queda em cosseno até `piso * lr`."""
    if passo < aquecimento:
        return lr * (passo + 1) / aquecimento
    progresso = min(1.0, (passo - aquecimento) / max(1, passos - aquecimento))
    return lr * (piso + (1 - piso) * 0.5 * (1 + math.cos(math.pi * progresso)))


@torch.no_grad()
def perda_media(modelo: mdl.TransformerPequeno, dados, lote: int = 256) -> float:
    """Erro médio por token de SAÍDA (modo avaliação: sem dropout)."""
    ids, mascara, _ = dados
    modelo.eval()
    total, contagem = 0.0, 0.0
    for i in range(0, ids.shape[0], lote):
        x, m = ids[i:i + lote], mascara[i:i + lote]
        logits = modelo(x[:, :-1])
        alvo, mm = x[:, 1:], m[:, 1:]
        por_token = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), alvo.reshape(-1),
                                                      reduction="none").view_as(alvo)
        total += float((por_token * mm).sum())
        contagem += float(mm.sum())
    return total / contagem


def treinar(corpus_treino, dados_val, vocab: Vocabulario, cfg: mdl.ConfigModelo, passos: int = 3000, lote: int = 64,
            lr: float = 3e-3, semente: int = 42, avaliar_a_cada: int = 200, paciencia: int = 6,
            log: Callable[[str], None] = lambda s: None,
            ao_avaliar: Optional[Callable[[dict], None]] = None) -> Tuple[mdl.TransformerPequeno, List[dict]]:
    """Treina e devolve (melhor modelo pela validação, histórico). `ao_avaliar(reg)` recebe cada ponto da curva."""
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    ids, mascara, _ = corpus_treino
    modelo = mdl.TransformerPequeno(cfg)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.01)
    gerador = torch.Generator().manual_seed(semente)
    historico: List[dict] = []
    melhor, melhor_estado, sem_melhora = float("inf"), None, 0
    inicio = time.perf_counter()
    perdas_recentes: List[float] = []
    for passo in range(1, passos + 1):
        modelo.train()
        for grupo in otimizador.param_groups:
            grupo["lr"] = lr_no_passo(passo - 1, passos, lr)
        idx = torch.randint(0, ids.shape[0], (lote,), generator=gerador)
        x, m = ids[idx], mascara[idx]
        logits = modelo(x[:, :-1])                               # forward
        perda = mdl.perda_mascarada(logits, x[:, 1:], m[:, 1:])  # loss
        otimizador.zero_grad(set_to_none=True)
        perda.backward()                                         # backward
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        otimizador.step()                                        # step
        perdas_recentes.append(float(perda.detach()))
        if passo % avaliar_a_cada == 0 or passo == passos:
            p_val = perda_media(modelo, dados_val)
            reg = {"passo": passo, "perda_treino": round(float(np.mean(perdas_recentes)), 4),
                   "perda_validacao": round(p_val, 4), "segundos": round(time.perf_counter() - inicio, 1)}
            perdas_recentes = []
            historico.append(reg)
            if ao_avaliar is not None:
                ao_avaliar(reg)
            log(f"passo {passo:5d} | treino {reg['perda_treino']:.4f} | validação {reg['perda_validacao']:.4f} "
                f"| {reg['segundos']}s")
            if p_val < melhor - 1e-4:
                melhor, melhor_estado, sem_melhora = p_val, copy.deepcopy(modelo.state_dict()), 0
            else:
                sem_melhora += 1
                if sem_melhora >= paciencia:
                    log(f"parada antecipada: {paciencia} avaliações sem melhorar a validação")
                    break
    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    modelo.eval()
    return modelo, historico


# ======================================================================================
# Avaliação
# ======================================================================================
@torch.no_grad()
def acuracia_com_resposta_certa_na_entrada(modelo, vocab: Vocabulario, dados) -> Dict[str, float]:
    """Intenção e atividade previstas com o roteiro certo nas posições anteriores ("teacher forcing")."""
    ids, _, inicios = dados
    modelo.eval()
    ids_int = torch.tensor(vocab.ids_de(c.INTENCAO_TOKENS))
    ids_ativ = torch.tensor([i for i, t in enumerate(vocab.itos) if t.startswith("a_")])
    ok_int = ok_ativ = 0
    for i in range(0, ids.shape[0], 256):
        x, ini = ids[i:i + 256], inicios[i:i + 256]
        logits = modelo(x)
        linhas = torch.arange(x.shape[0])
        prev_int = ids_int[logits[linhas, ini - 1][:, ids_int].argmax(dim=1)]
        prev_ativ = ids_ativ[logits[linhas, ini + 1][:, ids_ativ].argmax(dim=1)]
        ok_int += int((prev_int == x[linhas, ini]).sum())
        ok_ativ += int((prev_ativ == x[linhas, ini + 2]).sum())
    n = ids.shape[0]
    return {"intencao": ok_int / n, "atividade": ok_ativ / n}


def _marcadores(contexto: Sequence[str]) -> set:
    """Marcadores que existem para este contexto (como em Contexto.valores, mas a partir dos tokens).

    A próxima atividade (<prox>, <tempo>) sempre existe na rotina usada no treino; <evento>/<fato>/<info> vêm da
    ficha e da memória (o servidor confere se existem antes de responder)."""
    saida = {c.MARCADOR_PROX, c.MARCADOR_TEMPO, c.MARCADOR_EVENTO, c.MARCADOR_FATO, c.MARCADOR_INFO}
    if "s_nd" in contexto:
        return saida
    if "t_nd" not in contexto:
        saida.add(c.MARCADOR_TEMP)
    if "u_nd" not in contexto:
        saida.add(c.MARCADOR_UMID)
    return saida


# Perguntas reais feitas no celular (prints de 26/11/2026) e a intenção certa. Teste de regressão: mede se o modelo
# novo acerta exatamente os casos em que o anterior errou.
PERGUNTAS_REAIS = (
    ("Agora estou em casa", "relato"), ("Agora estou na aula do Gabriel, mlops", "relato"),
    # v1.1: "compromissos de um dia/período" passou a ser "semana" (lista o dia ou o período, com os planos guardados);
    # "agenda" ficou só para "o que vem a seguir / quanto falta". Antes (01/12) estas três eram "agenda".
    ("Amanhã quais meus compromissos??", "semana"), ("Hoje a noite tenho compromisso?", "semana"),
    ("Hoje a noite", "semana"), ("Como estava a temperatura semana passada?", "outro_momento"),
    ("Como estava a temperatura ontem à tarde", "outro_momento"), ("O que é redes neurais", "desconhecida"),
    ("Na faculdade não é ventilador, é ar-condicionado", "comentario"), ("Obrigado!", "comentario"),
    ("Ola", "saudacao"), ("Como está a umidade?", "umidade"),
    # prints de 28/11/2026 (memória da Aura)
    ("Como vc se chama?", "ajuda"), ("Qual as aulas tenho durante a semana?", "semana"),
    ("Quais os professores tenho", "perguntar_fato"), ("Mais tarde irei para a igreja", "plano"),
    ("Mais tarde vou ir para a igreja", "plano"), ("Meu professor de MLOps é o Gabriel", "ensinar"),
    # prints de 01/12/2026: pedidos da rotina do dia que o modelo antigo tomou por "plano" (frases NÃO estão no treino)
    ("Como estar a rotina hoje", "semana"), ("Rotina completa de hoje", "semana"), ("Fale a rotina de hoje", "semana"),
    ("Fale a rotina completa", "semana"), ("Pode me confirmar rotina de hoje para as 19?", "semana"),
    ("Estou em casa", "relato"),
)
CONTEXTO_DOS_PRINTS = ("d_qui", "h18", "p_noite", "r_compromisso", "s_ok", "t_muito_quente", "u_seca", "l_baixa")


def avaliar_perguntas(modelo, vocab: Vocabulario, casos: Sequence[Tuple[str, str]], contexto=CONTEXTO_DOS_PRINTS,
                      semente: int = 0) -> Dict[str, object]:
    """Intenção que o modelo escolhe para cada frase (num mesmo contexto) e a taxa de acerto."""
    def logits_fn(ids: List[int]) -> np.ndarray:
        with torch.no_grad():
            return modelo(torch.tensor([ids], dtype=torch.long))[0, -1].numpy()

    gerador = Gerador(vocab, logits_fn)
    contexto = tuple(t if t in vocab.stoi else c.RELATO_NENHUM for t in contexto)
    linhas = []
    for i, (frase, esperada) in enumerate(casos):
        g = gerador.gerar(contexto, tx.tokens_usuario(frase), _marcadores(contexto), semente=semente + i)
        linhas.append({"pergunta": frase, "esperada": esperada, "modelo": g.intencao,
                       "confianca": round(g.prob_intencao, 2), "acertou": g.intencao == esperada,
                       "resposta": tx.juntar_resposta(g.resposta)})
    return {"acerto": sum(x["acertou"] for x in linhas) / max(1, len(linhas)), "casos": linhas}


def avaliar_geracao(modelo, vocab: Vocabulario, exemplos: Sequence[gc.Exemplo], respostas_do_treino: set, n: int = 150,
                    semente: int = 0, erros: Optional[list] = None) -> Tuple[Dict[str, float], List[dict]]:
    """Gera de verdade (token a token) para `n` exemplos do conjunto e mede o que importa para o servidor."""
    def logits_fn(ids: List[int]) -> np.ndarray:
        with torch.no_grad():
            return modelo(torch.tensor([ids], dtype=torch.long))[0, -1].numpy()

    gerador = Gerador(vocab, logits_fn)
    rng = random.Random(semente)
    escolhidos = rng.sample(list(exemplos), min(n, len(exemplos)))
    ok_int = ok_ativ = terminou = novas = marcadores_ok = 0
    n_ficha = ok_ficha = 0
    distintas = set()
    amostras: List[dict] = []
    for i, e in enumerate(escolhidos):
        disponiveis = _marcadores(e.contexto)
        g = gerador.gerar(e.contexto, e.usuario, disponiveis, semente=semente + i)
        sem_trava = gerador.gerar(e.contexto, e.usuario, disponiveis, semente=semente + i,
                                  proibir_marcadores_sem_valor=False)
        ok_int += g.intencao == e.intencao
        if e.intencao in gc.MEMORIA:
            n_ficha += 1
            ok_ficha += tuple(g.ficha) == tuple(e.ficha)
        ok_ativ += g.atividade == e.atividade
        terminou += g.terminou
        novas += g.resposta not in respostas_do_treino
        distintas.add(g.resposta)
        marcadores_ok += not tx.marcadores_sem_valor(" ".join(sem_trava.resposta), {m: "" for m in disponiveis})
        if erros is not None and (g.intencao != e.intencao or g.atividade != e.atividade):
            erros.append({"pessoa": " ".join(e.usuario), "contexto": " ".join(e.contexto),
                          "intencao_esperada": e.intencao, "intencao_modelo": g.intencao,
                          "confianca_intencao": round(g.prob_intencao, 2), "atividade_esperada": e.atividade,
                          "atividade_modelo": g.atividade, "confianca_atividade": round(g.prob_atividade, 2),
                          "resposta": tx.juntar_resposta(g.resposta)})
        if len(amostras) < 10:
            amostras.append({"contexto": " ".join(e.contexto), "pessoa": " ".join(e.usuario),
                             "intencao": g.intencao, "atividade": g.atividade,
                             "confianca_atividade": round(g.prob_atividade, 2), "ficha": " ".join(g.ficha),
                             "resposta": tx.juntar_resposta(g.resposta)})
    n_real = len(escolhidos)
    return ({"exemplos": n_real, "intencao": ok_int / n_real, "atividade": ok_ativ / n_real,
             "terminou_sozinho": terminou / n_real, "frases_novas": novas / n_real,
             "respostas_distintas": len(distintas) / n_real,
             "marcadores_corretos_sem_trava": marcadores_ok / n_real,
             "ficha_exata": ok_ficha / n_ficha if n_ficha else 0.0, "exemplos_com_ficha": n_ficha}, amostras)


_RR_PARA_NOSSA = {"saudacao": "saudacao", "historico": "desconhecida", "conselho": "conselho", "rotina": "rotina",
                  "temperatura": "temperatura", "umidade": "umidade", "luz": "luz", "ambiente": "ambiente",
                  "desconhecida": "desconhecida", "vazio": "desconhecida"}


def baselines(treino: Sequence[gc.Exemplo], teste: Sequence[gc.Exemplo], rotina: ro.Rotina) -> Dict[str, float]:
    """Comparações simples (sem aprendizado de rede): se o modelo não ganhar delas, não valeu a pena."""
    from servidor import respostas_regras as rr
    mais_ativ = max({e.atividade for e in treino}, key=lambda a: sum(e.atividade == a for e in treino))
    mais_int = max(c.INTENCOES, key=lambda i: sum(e.intencao == i for e in treino))
    n = len(teste)
    ativ_maioria = sum(e.atividade == mais_ativ for e in teste) / n
    int_maioria = sum(e.intencao == mais_int for e in teste) / n
    com_ts = [e for e in teste if e.ts is not None]
    ativ_rotina = (sum(ro.atividade_efetiva(rotina, (), datetime.fromtimestamp(e.ts, tz=ro.FUSO_LOCAL))[0] == e.atividade
                       for e in com_ts) / len(com_ts)) if com_ts else float("nan")
    int_regras = sum(_RR_PARA_NOSSA[rr.detectar_intencao(" ".join(e.usuario))] == e.intencao for e in teste) / n
    return {"atividade_mais_frequente": ativ_maioria, "atividade_so_pela_rotina": ativ_rotina,
            "intencao_mais_frequente": int_maioria, "intencao_por_palavras_chave": int_regras}


# ======================================================================================
# Salvar e carregar
# ======================================================================================
def salvar_modelo(pasta, modelo: mdl.TransformerPequeno, vocab: Vocabulario, atividades: Sequence[str],
                  relatorio: dict, agora: Optional[datetime] = None) -> None:
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    mdl.exportar_npz(modelo, pasta / "pesos.npz")
    vocab.salvar(pasta / "vocab.json")
    config = {"versao": VERSAO_MODELO, "arquitetura": mdl.config_como_dict(modelo.cfg), "atividades": list(atividades),
              "treinado_em": (agora or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
              "aviso": AVISO_PROTOTIPO}
    (pasta / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    (pasta / "relatorio.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=1, default=float),
                                          encoding="utf-8")


# ======================================================================================
# Linha de comando
# ======================================================================================
def montar_corpus(leituras, cfg_sensores: dict, rotina: ro.Rotina, relatos, semente: int = 42, n_treino: int = 6000,
                  n_validacao: int = 600, n_teste: int = 600, n_cobertura: int = 3000, conversas=()):
    """(corpus, atividades, gramática): a camada CURATED montada a partir das leituras (camada PROCESSED)."""
    atividades = gc.atividades_do_modelo(rotina)
    g = gc.carregar_gramatica(atividades)
    corpus = gc.construir_corpus(leituras, cfg_sensores, rotina, g, relatos, semente=semente, n_treino=n_treino,
                                 n_validacao=n_validacao, n_teste=n_teste, n_cobertura=n_cobertura,
                                 conversas=conversas)
    return corpus, atividades, g


def treinar_run(corpus, atividades, passos: int = 2000, lote: int = 64, lr: float = 3e-3, semente: int = 42,
                n_embd: int = 64, n_layer: int = 3, n_head: int = 4, dropout: float = 0.1,
                log: Callable[[str], None] = print, ao_avaliar=None):
    """Um experimento: vocabulário SÓ do treino, modelo com pesos aleatórios, treino, melhor ponto pela validação.
    Não toca no TESTE. Devolve (modelo, vocab, dados codificados, histórico)."""
    p_usuario, p_resposta = gc.palavras_do_corpus(corpus["treino"])
    vocab = construir_vocabulario(atividades, p_usuario, p_resposta)
    dados = {p: codificar_conjunto(corpus[p], vocab) for p in gc.PARTES}
    cfg = mdl.ConfigModelo(vocab_size=len(vocab), block_size=sq.BLOCK_SIZE, n_layer=n_layer, n_head=n_head,
                           n_embd=n_embd, dropout=dropout)
    log(f"exemplos: " + ", ".join(f"{p}={len(corpus[p])}" for p in gc.PARTES)
        + f" | vocabulário: {len(vocab)} | parâmetros: {mdl.contar_parametros(mdl.TransformerPequeno(cfg)):,}".replace(",", "."))
    log(f"erro esperado de um modelo que chuta (ln do vocabulário): {math.log(len(vocab)):.3f}")
    modelo, historico = treinar(dados["treino"], dados["validacao"], vocab, cfg, passos, lote, lr, semente, log=log,
                                ao_avaliar=ao_avaliar)
    return modelo, vocab, dados, historico


def avaliar_no_teste(modelo, vocab, dados, corpus, g, rotina: ro.Rotina, historico, semente: int = 42,
                     n_geracao: int = 150, n_leituras: int = 0, dias: float = 0.0, n_relatos: int = 0) -> dict:
    """Abre o TESTE (uma vez, depois da escolha do modelo) e monta o relatório completo."""
    perda_teste = perda_media(modelo, dados["teste"])
    tf = acuracia_com_resposta_certa_na_entrada(modelo, vocab, dados["teste"])
    respostas_treino = {e.resposta for e in corpus["treino"]}
    erros: List[dict] = []
    gen, amostras = avaliar_geracao(modelo, vocab, corpus["teste"], respostas_treino, n_geracao, semente, erros)
    base = baselines(corpus["treino"], corpus["teste"], rotina)
    reais = avaliar_perguntas(modelo, vocab, PERGUNTAS_REAIS, semente=semente)
    fora = avaliar_perguntas(modelo, vocab, [(f, "desconhecida") for f in g["usuario"]["desconhecida_teste"]],
                             semente=semente)
    return {"erros_no_teste": erros,
        "parametros": mdl.contar_parametros(modelo), "vocabulario": len(vocab), "passos_feitos": historico[-1]["passo"],
        "leituras": n_leituras, "dias_de_dados": round(dias, 2), "relatos_reais": n_relatos,
        "exemplos": {p: len(corpus[p]) for p in gc.PARTES}, "perda_inicial_esperada": round(math.log(len(vocab)), 4),
        "melhor_perda_validacao": min(h["perda_validacao"] for h in historico),
        "perda_teste": round(perda_teste, 4), "perplexidade_teste": round(math.exp(perda_teste), 3),
        "acuracia_teste_com_roteiro_certo": tf, "geracao_no_teste": gen, "baselines_no_teste": base,
        "perguntas_reais": reais, "fora_do_assunto_nunca_vistas": fora,
        "historico": historico, "amostras": amostras,
        "avisos": [
            AVISO_PROTOTIPO,
            "Os rótulos de atividade dos exemplos vêm da rotina cadastrada (e dos relatos reais, se houver). Acertar a "
            "atividade mostra que o modelo reproduziu essa rotina, não que descobriu um padrão novo.",
            f"Dados de {dias:.1f} dia(s): horários que não aparecem no teste não foram avaliados.",
            "Os exemplos de 'cobertura' (horários sorteados na semana) e a degradação do sensor são simulados.",
        ],
    }


def executar(leituras, cfg_sensores: dict, rotina: ro.Rotina, relatos, pasta_saida, passos: int = 2000, lote: int = 64,
             lr: float = 3e-3, semente: int = 42, n_treino: int = 6000, n_validacao: int = 600, n_teste: int = 600,
             n_cobertura: int = 3000, n_embd: int = 64, n_layer: int = 3, n_head: int = 4, dropout: float = 0.1,
             n_geracao: int = 150, log: Callable[[str], None] = print, rastreio=None, conversas=()) -> dict:
    """Treino único (sem comparação de experimentos): monta o corpus, treina, avalia no teste e salva."""
    corpus, atividades, g = montar_corpus(leituras, cfg_sensores, rotina, relatos, semente, n_treino, n_validacao,
                                          n_teste, n_cobertura, conversas)
    log(f"leituras: {len(leituras)}")
    ao_avaliar = (lambda reg: rastreio.metricas(reg, reg["passo"])) if rastreio is not None else None
    modelo, vocab, dados, historico = treinar_run(corpus, atividades, passos, lote, lr, semente, n_embd, n_layer,
                                                  n_head, dropout, log, ao_avaliar)
    dias = (max(x.ts for x in leituras) - min(x.ts for x in leituras)) / 86400
    relatorio = avaliar_no_teste(modelo, vocab, dados, corpus, g, rotina, historico, semente, n_geracao,
                                 len(leituras), dias, len(relatos))
    salvar_modelo(pasta_saida, modelo, vocab, atividades, relatorio)
    return relatorio


def imprimir_relatorio(r: dict, log: Callable[[str], None] = print) -> None:
    pct = lambda x: f"{100 * x:.1f}%"
    t, b, gen = r["acuracia_teste_com_roteiro_certo"], r["baselines_no_teste"], r["geracao_no_teste"]
    log("\n=== RESULTADO NO TESTE (congelado, visto uma vez) ===")
    log(f"perda {r['perda_teste']} (chute puro seria {r['perda_inicial_esperada']}) | perplexidade {r['perplexidade_teste']}")
    log(f"intenção: modelo {pct(t['intencao'])} | palavras-chave {pct(b['intencao_por_palavras_chave'])} | "
        f"mais frequente {pct(b['intencao_mais_frequente'])}")
    log(f"atividade: modelo {pct(t['atividade'])} | só pela rotina {pct(b['atividade_so_pela_rotina'])} | "
        f"mais frequente {pct(b['atividade_mais_frequente'])}")
    log(f"gerando de verdade ({gen['exemplos']} casos): terminou sozinho {pct(gen['terminou_sozinho'])} | "
        f"frases novas {pct(gen['frases_novas'])} | respostas distintas {pct(gen['respostas_distintas'])} | "
        f"marcadores corretos sem a trava {pct(gen['marcadores_corretos_sem_trava'])}")
    if gen.get("exemplos_com_ficha"):
        log(f"memória: ficha extraída exatamente certa em {pct(gen['ficha_exata'])} dos {gen['exemplos_com_ficha']} "
            "casos (nomes e lugares do teste nunca apareceram no treino)")
    if "perguntas_reais" in r:
        fora = r["fora_do_assunto_nunca_vistas"]
        log(f"fora do assunto (20 perguntas nunca vistas no treino): recusou {pct(fora['acerto'])}")
        log(f"perguntas reais dos prints: acertou a intenção em {pct(r['perguntas_reais']['acerto'])}")
        for x in r["perguntas_reais"]["casos"]:
            log(f"  {'ok ' if x['acertou'] else 'ERRO'} {x['pergunta']!r} -> {x['modelo']} ({int(100 * x['confianca'])}%)"
                f" | {x['resposta']}")
    log("\nExemplos gerados pelo modelo:")
    for a in r["amostras"][:5]:
        log(f"  [{a['contexto']}] pessoa: {a['pessoa']!r}\n    -> {a['intencao']} | {a['atividade']} "
            f"({int(100 * a['confianca_atividade'])}%) | {a['resposta']}")
    log("\nAvisos:")
    for aviso in r["avisos"]:
        log(f"  - {aviso}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    from coleta.baixar_firebase import ler_csv
    ap = argparse.ArgumentParser(description="Treina o Transformer pequeno do zero (CPU).")
    ap.add_argument("--csv", default="data/raw/leituras.csv")
    ap.add_argument("--relatos", default="data/raw/atividades.csv")
    ap.add_argument("--saida", default=PASTA_PADRAO)
    ap.add_argument("--passos", type=int, default=2000)
    ap.add_argument("--lote", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--camadas", type=int, default=3)
    ap.add_argument("--embd", type=int, default=64)
    ap.add_argument("--cabecas", type=int, default=4)
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    cfg_sensores = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    rotina = ro.ler_rotina("rotina.yaml")
    try:
        leituras = ler_csv(args.csv)
        relatos = gc.ler_relatos_csv(args.relatos, gc.atividades_do_modelo(rotina))
        from coleta.preparar import validar_conversas
        conversas, _ = validar_conversas(Path(args.relatos).parent / "conversas.jsonl")
        from ia.rastreio import Rastreio
        params = {"passos": args.passos, "lote": args.lote, "lr": args.lr, "semente": args.semente,
                  "n_layer": args.camadas, "n_embd": args.embd, "n_head": args.cabecas, "dados": args.csv}
        with Rastreio("treino-unico", params) as r:
            relatorio = executar(leituras, cfg_sensores, rotina, relatos, args.saida, args.passos, args.lote, args.lr,
                                 args.semente, n_layer=args.camadas, n_embd=args.embd, n_head=args.cabecas, rastreio=r,
                                 conversas=conversas)
            r.metricas({k: relatorio[k] for k in ("perda_teste", "perplexidade_teste", "melhor_perda_validacao")})
    except (ValueError, OSError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 1
    imprimir_relatorio(relatorio)
    print(f"\nModelo salvo em {args.saida}/ (pesos.npz, vocab.json, config.json, relatorio.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
