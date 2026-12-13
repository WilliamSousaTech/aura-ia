# Experimentos

**Hipótese:** Com a gramática maior e 3000 passos, 1e-2 e 3e-3 ficam próximas (diferença menor que 3 % na perda de validação) e 1e-3 continua atrás, porque aprende devagar no mesmo número de passos.

Mesmos dados (CURATED), mesma semente e mesma arquitetura; só a taxa de aprendizado muda. A escolha usa a **validação**; o **teste** foi aberto uma única vez, só para o escolhido.

| Experimento | lr | Passos | Melhor perda de validação | Perda final de treino | Tempo (s) | MLflow run |
|---|---|---|---|---|---|---|
| lr_1e-2 | 0.01 | 3000 | 0.1736 | 0.1700 | 512.0 | `7ef6a67e` |
| lr_3e-3 ✅ | 0.003 | 3000 | 0.1701 | 0.1710 | 494.2 | `7213518e` |
| lr_1e-3 | 0.001 | 3000 | 0.1740 | 0.1876 | 508.6 | `d2ee6934` |

## Resultado no teste reservado (lr_3e-3)

| Métrica | Modelo | Baseline |
|---|---|---|
| Perda (cross-entropy) | 0.1689 | 6.9985 (chute uniforme) |
| Intenção (geração) | 99.3% | 34.7% (palavras-chave) · 14.3% (mais frequente) |
| Atividade | 100.0% | 53.5% (só a rotina) |
| Terminou sozinho | 100.0% | — |
| Respostas distintas | 78.7% | — |
| Ficha da memória exata (nomes novos) | 90.2% | — |
| Perguntas reais dos prints | 95.8% | — |
| Fora do assunto recusadas | 95.0% | — |
