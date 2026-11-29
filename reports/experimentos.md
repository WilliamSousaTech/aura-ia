# Experimentos

**Hipótese:** Com os mesmos dados e 2000 passos, a taxa de aprendizado decide a qualidade: 1e-2 tende a oscilar, 1e-3 aprende devagar e 3e-3 equilibra velocidade e estabilidade (menor perda de validação).

Mesmos dados (CURATED), mesma semente e mesma arquitetura; só a taxa de aprendizado muda. A escolha usa a **validação**; o **teste** foi aberto uma única vez, só para o escolhido.

| Experimento | lr | Passos | Melhor perda de validação | Perda final de treino | Tempo (s) | MLflow run |
|---|---|---|---|---|---|---|
| lr_1e-2 | 0.01 | 2000 | 0.1727 | 0.1816 | 818.2 | `cd0bb6b4` |
| lr_3e-3 ✅ | 0.003 | 2000 | 0.1707 | 0.1836 | 804.0 | `b5b8c9d2` |
| lr_1e-3 | 0.001 | 2000 | 0.1915 | 0.2150 | 831.7 | `790e591f` |

## Resultado no teste reservado (lr_3e-3)

| Métrica | Modelo | Baseline |
|---|---|---|
| Perda (cross-entropy) | 0.1825 | 6.8341 (chute uniforme) |
| Intenção (geração) | 96.7% | 34.5% (palavras-chave) · 20.0% (mais frequente) |
| Atividade | 99.0% | 33.3% (só a rotina) |
| Terminou sozinho | 100.0% | — |
| Respostas distintas | 86.7% | — |
| Ficha da memória exata (nomes novos) | 88.0% | — |
| Perguntas reais dos prints | 100.0% | — |
| Fora do assunto recusadas | 85.0% | — |
