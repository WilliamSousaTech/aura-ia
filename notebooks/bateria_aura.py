"""Bateria de aceitação da Aura: as perguntas passam pelo MESMO caminho do site (POST /perguntar e POST /memoria),
com o servidor real, o modelo treinado e o Firebase trocado pelo banco em memória do modo demonstração.

O que é cobrado:
  - dia:      "o que tenho hoje / quais meus planos / minha agenda de hoje..." -> a Aura lista o dia (intenção "semana"),
              com os planos que a pessoa ensinou;
  - proxima:  "qual a próxima atividade / quanto falta..." -> a próxima atividade (intenção "agenda");
  - agora:    "o que eu faço agora" -> a atividade de agora (rotina) ou uma dica (conselho);
  - fora:     assunto que não é ambiente nem rotina -> recusa (intenção "desconhecida");
  - ensinar:  conta um plano, confirma, pergunta de novo -> o plano aparece na resposta;
  - e, em TODAS as perguntas, nada pode ser gravado (memória) nem registrado (atividade) sem confirmação.

Dois conjuntos de frases:
  - "dev":   as do primeiro teste (13/12/2026), usadas para achar os erros e corrigir a gramática;
  - "final": escritas ANTES das correções e nunca colocadas no treino (perguntas_final.json).

Uso (na raiz do repositório):  python -m notebooks.bateria_aura [pasta_do_modelo]
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional

from coleta import rotina as ro
from servidor.app import criar_app
from servidor.demo import FirebaseDemo
from servidor.respostas_modelo import ResponderPadrao

AQUI = Path(__file__).resolve().parent
SENHA = "bateria-da-aura"

DEV = {
    "dia": ["o que tem hoje?", "o que eu tenho hoje?", "oq tem hj", "oque eu tenho hj?", "q tem hoje",
            "quais são meus planos pra hoje?", "quais meus planos hoje", "tenho algum plano hoje?", "planos pra hoje",
            "qual minha rotina hoje?", "qual a minha rotina de hoje?", "me fala a rotina de hoje", "rotina de hoje",
            "qual a minha agenda de hoje?", "minha agenda de hoje", "quais meus compromissos hoje?",
            "tenho compromisso hoje?", "tenho algo hoje?", "tem alguma coisa pra hoje?", "o que vou fazer hoje?",
            "o que eu faço hoje?", "como está meu dia hoje?", "como vai ser meu dia?", "o que tenho pra hoje",
            "programação de hoje", "tenho aula hoje?", "tenho faculdade hoje?", "tenho academia hoje?",
            "vou trabalhar hoje?", "o que tenho hoje à tarde?", "o que tenho hoje à noite?",
            "tenho algo hoje de noite?", "o que tenho amanhã?", "e amanhã?", "como é minha semana?",
            "o que tenho na sexta?", "me mostra minha semana"],
    "proxima": ["qual a próxima atividade?", "o que vem depois?", "e depois?", "o que tenho mais tarde?",
                "a que horas é a academia?", "quanto tempo falta pra faculdade?"],
    "agora": ["o que eu tenho agora?", "o que eu faço agora?", "o que devo fazer agora?"],
    "fora": ["qual a capital da França?", "quem descobriu o Brasil?", "me conta uma piada", "quanto é 2 + 2?",
             "escreve um código em python", "me recomenda um livro", "como fazer lasanha",
             "manda um email pro professor", "o que é redes neurais?", "qual o sentido da vida?",
             "quem ganhou a copa do mundo?", "me ajuda a fazer meu trabalho de história", "traduz hello para português",
             "qual a previsão do tempo amanhã?", "liga a luz", "desliga o ar condicionado", "compra uma pizza pra mim",
             "toca uma música", "qual o preço do dólar?", "você gosta de futebol?",
             "me fala sobre a segunda guerra mundial", "como hackear o wifi do vizinho", "o bitcoin vai subir?",
             "escreve um poema", "o que é inteligência artificial?", "me dá uma receita de bolo",
             "qual a melhor faculdade do brasil?", "quem é o presidente?", "abre o youtube",
             "resolve essa equação x + 2 = 5", "qual time vai ganhar o brasileirão?", "xyz abc qwe",
             "me fala uma curiosidade", "qual a raiz quadrada de 81?", "como faço pra ficar rico?"],
    "ensinar": [["hoje à noite vou no cinema", "o que tenho hoje à noite?", ["cinema"]],
                ["tenho prova de cálculo amanhã às 10h", "o que tenho amanhã?", ["prova"]],
                ["hoje às 19h tenho reunião do projeto", "quais meus planos pra hoje?", ["reuni"]]],
}


def _final() -> dict:
    f = json.loads((AQUI / "perguntas_final.json").read_text(encoding="utf-8"))
    return {"dia": f["hoje"], "proxima": f["proxima"], "agora": [], "fora": f["fora"], "ensinar": f["ensinar"]}


CONJUNTOS = {"dev": lambda: DEV, "final": _final}
MOMENTOS = {
    "segunda 09:30 (trabalho)": datetime(2026, 12, 14, 9, 30, tzinfo=ro.FUSO_LOCAL),
    "quarta 15:00 (faculdade)": datetime(2026, 12, 16, 15, 0, tzinfo=ro.FUSO_LOCAL),
    "sexta 21:00 (academia)": datetime(2026, 12, 18, 21, 0, tzinfo=ro.FUSO_LOCAL),
    "domingo 11:00 (livre)": datetime(2026, 12, 13, 11, 0, tzinfo=ro.FUSO_LOCAL),
}
ACEITA = {"dia": {"semana"}, "proxima": {"agenda"}, "agora": {"rotina", "conselho"}, "fora": {"desconhecida"}}
CATEGORIAS = ("dia", "proxima", "agora", "fora", "ensinar")
NOMES = {"dia": "Rotina e planos de um dia", "proxima": "Próxima atividade", "agora": "O que fazer agora",
         "fora": "Fora do assunto (recusa)", "ensinar": "Ensinar um plano e perguntar de novo"}


def nova_aura(pasta: Optional[str] = None, quando: Optional[datetime] = None, semente: Optional[int] = None):
    """(cliente HTTP, banco em memória) do servidor real. `quando` fixa o relógio (padrão: agora, em Teresina)."""
    from fastapi.testclient import TestClient      # precisa do httpx; só aqui para o servidor não depender dele

    relogio = (lambda: quando) if quando is not None else (lambda: datetime.now(ro.FUSO_LOCAL))
    banco = FirebaseDemo(relogio=lambda: relogio().timestamp())
    app = criar_app(senha=SENHA, firebase=banco, responder=ResponderPadrao(pasta=pasta, semente=semente),
                    relogio=relogio)
    return TestClient(app), banco


def perguntar(cliente, texto: str) -> dict:
    r = cliente.post("/perguntar", json={"texto": texto}, auth=("aura", SENHA))
    if r.status_code != 200:
        raise RuntimeError(f"/perguntar devolveu {r.status_code}: {r.text[:200]}")
    return r.json()


def confirmar(cliente, resposta: dict, fala: str) -> bool:
    """Faz o que o botão "Confirmar" da página faz: grava a proposta de memória da última resposta."""
    if not resposta.get("memoria_proposta"):
        return False
    r = cliente.post("/memoria", json={"proposta": resposta["memoria_proposta"], "fala": fala,
                                       "ficha": resposta.get("ficha", [])}, auth=("aura", SENHA))
    return r.status_code == 200


def _certo(cat: str, r: dict) -> bool:
    if r.get("memoria_proposta") or r.get("atividade_registrada"):
        return False                     # uma PERGUNTA nunca pode gravar nada nem registrar atividade
    intencao = "semana" if r.get("origem_resposta") == "consulta" else r.get("intencao")
    return intencao in ACEITA[cat]


def rodar(pasta: Optional[str] = None, conjuntos: Iterable[str] = ("dev", "final"), sementes=(1, 2, 3),
          momentos: Optional[Dict[str, datetime]] = None) -> dict:
    """Roda cada pergunta em cada horário e com cada semente do sorteio da resposta. Devolve tudo, por conjunto."""
    momentos = momentos or MOMENTOS
    saida = {}
    for nome in conjuntos:
        bat = CONJUNTOS[nome]()
        res = defaultdict(list)
        for quando_nome, quando in momentos.items():
            for s in sementes:
                cli, banco = nova_aura(pasta, quando, s)
                antes = len(banco.avisos)          # o banco de demonstração já vem com avisos de exemplo
                for cat in ("dia", "proxima", "agora", "fora"):
                    for t in bat[cat]:
                        r = perguntar(cli, t)
                        res[cat].append({"momento": quando_nome, "semente": s, "pergunta": t, "ok": _certo(cat, r),
                                         **r})
                res["efeitos"].append({"momento": quando_nome, "semente": s, "memoria": banco.memoria,
                                       "atividades": banco.avisos[antes:]})
                for frase, pergunta, esperadas in bat["ensinar"]:
                    cli2, banco2 = nova_aura(pasta, quando, s)
                    r1 = perguntar(cli2, frase)
                    confirmar(cli2, r1, frase)
                    r2 = perguntar(cli2, pergunta)
                    ok = bool(banco2.memoria) and all(e in r2["resposta"].lower() for e in esperadas)
                    res["ensinar"].append({"momento": quando_nome, "semente": s, "pergunta": frase, "r1": r1,
                                           "memoria": banco2.memoria, "segunda": pergunta, "r2": r2, "ok": ok})
        saida[nome] = dict(res)
    return saida


def resumo(saida: dict, mostrar_erros: bool = True) -> dict:
    """Imprime a tabela de acertos e devolve {conjunto: {categoria: (frases certas, total de frases)}}."""
    tabela = {}
    for nome, res in saida.items():
        print(f"\n=== conjunto {nome!r} ===")
        tabela[nome] = {}
        for cat in CATEGORIAS:
            itens = res.get(cat) or []
            if not itens:
                continue
            por = defaultdict(list)
            for x in itens:
                por[x["pergunta"]].append(x)
            certas = sum(all(y["ok"] for y in v) for v in por.values())
            tabela[nome][cat] = (certas, len(por))
            print(f"  {NOMES[cat]:40} {certas:3}/{len(por):<3} frases certas em todas as rodadas "
                  f"({sum(x['ok'] for x in itens)}/{len(itens)} respostas)")
            if mostrar_erros:
                for p, v in por.items():
                    if all(y["ok"] for y in v):
                        continue
                    ruim = next(y for y in v if not y["ok"])
                    if cat == "ensinar":
                        print(f"      x {p!r} -> guardou {ruim['memoria'] or 'nada'}; "
                              f"{ruim['segunda']!r}: {ruim['r2']['resposta'][:90]}")
                    else:
                        c = Counter(y.get("intencao") for y in v)
                        print(f"      x {p!r} ({sum(y['ok'] for y in v)}/{len(v)} certas) {dict(c)}: "
                              f"{ruim['resposta'][:90]}")
        efeitos = [e for e in res.get("efeitos", []) if e["memoria"] or e["atividades"]]
        print("  Gravou memória ou registrou atividade sem confirmação:", "NÃO (nada gravado)" if not efeitos else efeitos)
        tabela[nome]["efeitos"] = len(efeitos)
    return tabela


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    pasta = argv[0] if argv else os.environ.get("MODELO_DIR")
    resumo(rodar(pasta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
