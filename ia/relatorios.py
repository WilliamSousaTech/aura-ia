"""Evidências para a pasta reports/: curvas de treino × validação, tabela dos experimentos, métricas e erros."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

# Cores fixas por experimento (mesma ordem sempre). Validadas para daltonismo: azul, laranja e roxo bem separados.
CORES = ("#2a6fdb", "#e07b00", "#8e44ad", "#2e8b57")


def curvas(runs: Sequence[dict], caminho) -> None:
    """Dois painéis lado a lado com a MESMA escala: perda de treino e perda de validação por passo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for eixo, chave, titulo in ((eixos[0], "perda_treino", "Treino"), (eixos[1], "perda_validacao", "Validação")):
        for i, r in enumerate(runs):
            h = r["historico"]
            eixo.plot([x["passo"] for x in h], [x[chave] for x in h], color=CORES[i % len(CORES)], linewidth=2,
                      marker="o", markersize=3, label=r["nome"] + (" (escolhido)" if r.get("escolhido") else ""))
        eixo.set_title(f"Perda de {titulo.lower()} (cross-entropy)")
        eixo.set_xlabel("passo do otimizador")
        eixo.grid(alpha=0.25)
        eixo.set_yscale("log")
    eixos[0].set_ylabel("perda (escala log)")
    eixos[1].legend(frameon=False)
    fig.suptitle("Aura: treino × validação nos experimentos", fontsize=12)
    fig.tight_layout()
    fig.savefig(caminho, dpi=130)
    plt.close(fig)


def tabela_experimentos(runs: Sequence[dict], escolhido: dict, hipotese: str, caminho) -> None:
    linhas = ["# Experimentos", "", f"**Hipótese:** {hipotese}", "",
              "Mesmos dados (CURATED), mesma semente e mesma arquitetura; só a taxa de aprendizado muda. "
              "A escolha usa a **validação**; o **teste** foi aberto uma única vez, só para o escolhido.", "",
              "| Experimento | lr | Passos | Melhor perda de validação | Perda final de treino | Tempo (s) | MLflow run |",
              "|---|---|---|---|---|---|---|"]
    for r in runs:
        h = r["historico"]
        linhas.append(f"| {r['nome']}{' ✅' if r.get('escolhido') else ''} | {r['params']['lr']} | {h[-1]['passo']} | "
                      f"{min(x['perda_validacao'] for x in h):.4f} | {h[-1]['perda_treino']:.4f} | "
                      f"{h[-1]['segundos']} | `{(r.get('run_id') or '-')[:8]}` |")
    rel = escolhido["relatorio"]
    t, b, g = rel["acuracia_teste_com_roteiro_certo"], rel["baselines_no_teste"], rel["geracao_no_teste"]
    linhas += ["", f"## Resultado no teste reservado ({escolhido['nome']})", "",
               "| Métrica | Modelo | Baseline |", "|---|---|---|",
               f"| Perda (cross-entropy) | {rel['perda_teste']} | {rel['perda_inicial_esperada']} (chute uniforme) |",
               f"| Intenção (geração) | {g['intencao']:.1%} | {b['intencao_por_palavras_chave']:.1%} (palavras-chave) · "
               f"{b['intencao_mais_frequente']:.1%} (mais frequente) |",
               f"| Atividade | {t['atividade']:.1%} | {b['atividade_so_pela_rotina']:.1%} (só a rotina) |",
               f"| Terminou sozinho | {g['terminou_sozinho']:.1%} | — |",
               f"| Respostas distintas | {g['respostas_distintas']:.1%} | — |",
               f"| Ficha da memória exata (nomes novos) | {g.get('ficha_exata', 0):.1%} | — |",
               f"| Perguntas reais dos prints | {rel['perguntas_reais']['acerto']:.1%} | — |",
               f"| Fora do assunto recusadas | {rel['fora_do_assunto_nunca_vistas']['acerto']:.1%} | — |"]
    Path(caminho).write_text("\n".join(linhas) + "\n", encoding="utf-8")


def _hipotese_do_erro(e: dict) -> str:
    esp, mod = e.get("intencao_esperada") or e.get("esperada"), e.get("intencao_modelo") or e.get("modelo")
    if esp != mod:
        if esp == "desconhecida":
            return "palavras gerais parecidas com as da rotina; poucas frases fora do assunto com essa forma"
        if {esp, mod} <= {"temperatura", "ambiente", "conselho", "umidade", "luz"}:
            return "intenções vizinhas: a frase fala de ambiente e de ação ao mesmo tempo"
        if {esp, mod} <= {"agenda", "rotina", "outro_momento"}:
            return "tempo verbal/momento ambíguo (agora × depois × antes)"
        return "frase curta ou com palavras fora do vocabulário do treino"
    return "atividade: o contexto (rotina/aviso) puxou para outra atividade que a palavra dita"


def erros(relatorio: dict, caminho, maximo: int = 15) -> List[dict]:
    """Junta erros reais (teste, perguntas dos prints e fora do assunto) com uma hipótese para cada um."""
    lista: List[dict] = []
    for c in relatorio["perguntas_reais"]["casos"] + relatorio["fora_do_assunto_nunca_vistas"]["casos"]:
        if not c["acertou"]:
            lista.append({"origem": "pergunta real/fora do assunto", "pessoa": c["pergunta"], "esperado": c["esperada"],
                          "predito": f"{c['modelo']} ({c['confianca']:.0%})", "hipotese": _hipotese_do_erro(c)})
    for e in relatorio.get("erros_no_teste", []):
        esperado = f"{e['intencao_esperada']} / {e['atividade_esperada']}"
        predito = f"{e['intencao_modelo']} ({e['confianca_intencao']:.0%}) / {e['atividade_modelo']} " \
                  f"({e['confianca_atividade']:.0%})"
        lista.append({"origem": "teste reservado", "pessoa": e["pessoa"], "esperado": esperado, "predito": predito,
                      "hipotese": _hipotese_do_erro(e)})
    lista = lista[:maximo]
    linhas = ["# Análise de erros (gerada automaticamente no fim do treino)", "",
              "Erros REAIS do modelo escolhido. A hipótese é um ponto de partida; a análise final é humana.", "",
              "| # | Origem | O que a pessoa disse | Esperado | Predito (confiança) | Hipótese |", "|---|---|---|---|---|---|"]
    for i, x in enumerate(lista, 1):
        linhas.append(f"| {i} | {x['origem']} | {x['pessoa']} | {x['esperado']} | {x['predito']} | {x['hipotese']} |")
    if not lista:
        linhas.append("| — | — | nenhum erro nos casos avaliados | — | — | — |")
    Path(caminho).write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return lista


def metricas(relatorio: dict, extra: Dict, caminho) -> None:
    g, t, b = relatorio["geracao_no_teste"], relatorio["acuracia_teste_com_roteiro_certo"], relatorio["baselines_no_teste"]
    dados = {"perda_teste": relatorio["perda_teste"], "perplexidade_teste": relatorio["perplexidade_teste"],
             "melhor_perda_validacao": relatorio["melhor_perda_validacao"], "intencao_geracao": round(g["intencao"], 4),
             "atividade": round(t["atividade"], 4), "baseline_intencao_palavras_chave": round(b["intencao_por_palavras_chave"], 4),
             "baseline_atividade_rotina": round(b["atividade_so_pela_rotina"], 4),
             "terminou_sozinho": round(g["terminou_sozinho"], 4), "respostas_distintas": round(g["respostas_distintas"], 4),
             "ficha_exata": round(g.get("ficha_exata", 0.0), 4),
             "perguntas_reais": round(relatorio["perguntas_reais"]["acerto"], 4),
             "fora_do_assunto": round(relatorio["fora_do_assunto_nunca_vistas"]["acerto"], 4),
             "parametros": relatorio["parametros"], **extra}
    Path(caminho).write_text(json.dumps(dados, ensure_ascii=False, indent=1), encoding="utf-8")
