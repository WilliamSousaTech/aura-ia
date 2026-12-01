# Experimentos

**Hipótese:** Com os mesmos dados e 2000 passos, a taxa de aprendizado decide a qualidade: 1e-2 tende a oscilar, 1e-3 aprende devagar e 3e-3 equilibra velocidade e estabilidade (menor perda de validação).

Mesmos dados (CURATED), mesma semente e mesma arquitetura; só a taxa de aprendizado muda. A escolha usa a **validação**; o **teste** foi aberto uma única vez, só para o escolhido.

| Experimento | lr | Passos | Melhor perda de validação | Perda final de treino | Tempo (s) | MLflow run |
|---|---|---|---|---|---|---|
| lr_1e-2 ✅ | 0.01 | 2000 | 0.1694 | 0.1792 | 819.9 | `12d8e587` |
| lr_3e-3 | 0.003 | 2000 | 0.1722 | 0.1831 | 796.9 | `af9f4e1e` |
| lr_1e-3 | 0.001 | 2000 | 0.1906 | 0.2135 | 799.4 | `f0816f2b` |

## Resultado no teste reservado (lr_1e-2)

| Métrica | Modelo | Baseline |
|---|---|---|
| Perda (cross-entropy) | 0.1739 | 6.848 (chute uniforme) |
| Intenção (geração) | 98.0% | 36.8% (palavras-chave) · 17.0% (mais frequente) |
| Atividade | 99.8% | 36.0% (só a rotina) |
| Terminou sozinho | 100.0% | — |
| Respostas distintas | 78.7% | — |
| Ficha da memória exata (nomes novos) | 81.8% | — |
| Perguntas reais dos prints | 100.0% | — |
| Fora do assunto recusadas | 85.0% | — |
