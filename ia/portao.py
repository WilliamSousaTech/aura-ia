"""Portão de qualidade: decide se um modelo recém-treinado pode ir para o site.

Uso: python -m ia.portao modelo/relatorio.json   (sai com 0 se aprovado, 1 se reprovado)

Critérios (todos medidos no TESTE congelado, que o treino nunca viu):
  - perda no teste abaixo de PERDA_MAXIMA (um chute puro fica perto de ln(vocabulário) ~ 5,7);
  - a intenção gerada acerta pelo menos tanto quanto o baseline de palavras-chave;
  - quase toda frase termina sozinha (<eos>);
  - os marcadores <temp>/<umid> só aparecem quando há leitura, mesmo sem a trava.
O acerto da atividade NÃO entra: ele é circular (o rótulo vem da rotina cadastrada).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

PERDA_MAXIMA = 0.5
TERMINOU_MINIMO = 0.95
MARCADORES_MINIMO = 0.99
EXEMPLOS_MINIMOS = 50


def _numero(d: dict, *chaves) -> float:
    valor = d
    for k in chaves:
        if not isinstance(valor, dict) or k not in valor:
            raise ValueError(f"relatório sem o campo {'.'.join(chaves)}")
        valor = valor[k]
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or valor != valor:
        raise ValueError(f"campo {'.'.join(chaves)} não é um número")
    return float(valor)


def motivos_para_reprovar(relatorio: dict) -> List[str]:
    """Lista vazia = aprovado. Relatório incompleto levanta ValueError (e o modelo não é publicado)."""
    if not isinstance(relatorio, dict):
        raise ValueError("relatório não é um objeto JSON")
    perda = _numero(relatorio, "perda_teste")
    exemplos = _numero(relatorio, "geracao_no_teste", "exemplos")
    intencao = _numero(relatorio, "geracao_no_teste", "intencao")
    terminou = _numero(relatorio, "geracao_no_teste", "terminou_sozinho")
    marcadores = _numero(relatorio, "geracao_no_teste", "marcadores_corretos_sem_trava")
    base = _numero(relatorio, "baselines_no_teste", "intencao_por_palavras_chave")
    motivos = []
    if exemplos < EXEMPLOS_MINIMOS:
        motivos.append(f"teste pequeno demais ({exemplos:.0f} exemplos; mínimo {EXEMPLOS_MINIMOS})")
    if perda >= PERDA_MAXIMA:
        motivos.append(f"perda no teste {perda:.3f} (máximo {PERDA_MAXIMA})")
    if intencao < base:
        motivos.append(f"intenção {intencao:.0%} pior que palavras-chave {base:.0%}")
    if terminou < TERMINOU_MINIMO:
        motivos.append(f"só {terminou:.0%} das frases terminaram sozinhas (mínimo {TERMINOU_MINIMO:.0%})")
    if marcadores < MARCADORES_MINIMO:
        motivos.append(f"marcadores corretos sem a trava {marcadores:.0%} (mínimo {MARCADORES_MINIMO:.0%})")
    return motivos


def principal(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    caminho = Path(argv[0] if argv else "modelo/relatorio.json")
    try:
        motivos = motivos_para_reprovar(json.loads(caminho.read_text(encoding="utf-8")))
    except (OSError, ValueError) as e:
        print(f"REPROVADO: não consegui ler {caminho} ({e})")
        return 1
    if motivos:
        print("REPROVADO: o site continua com o modelo anterior.")
        for m in motivos:
            print(f"  - {m}")
        return 1
    print("APROVADO: o modelo novo pode ir para o site.")
    return 0


if __name__ == "__main__":
    sys.exit(principal())
