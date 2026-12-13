# Aura versão 1.1 (13/12/2026)

Branch `aura-v1.1-professor`. A versão de 01/12 (commit `3d50574`) continua igual na `main`.
Notebook para rodar no Google Colab: [`notebooks/aura_professor.ipynb`](../notebooks/aura_professor.ipynb).

## Por que mudou

Antes de entregar o notebook, a Aura de 01/12 passou por uma bateria de testes pelo mesmo caminho do site
(`POST /perguntar` e `POST /memoria`). Cada pergunta rodou em 4 horários e com 3 sementes de sorteio da resposta.
Ela não passou em dois critérios:

1. **Planos e rotina de hoje, de todas as formas de perguntar.**
   - Perguntas como "minha agenda de hoje", "tenho compromisso hoje?" e "o que tenho hoje à noite?" davam só a
     próxima atividade e escondiam o plano que a pessoa tinha ensinado.
   - "planos pra hoje" era recusada.
   - "e amanhã?" recebia "Entendi, obrigado!".
2. **Fora do assunto, não responder e não fazer nada.**
   - "me recomenda um livro" e "como fazer lasanha" recebiam dica de ar-condicionado.
   - "desliga o ar condicionado" recebia "Entendi, obrigado!".
   - "me fala sobre a segunda guerra" listava a rotina.

## O que mudou

| Onde | Mudança |
|---|---|
| `ia/gramatica.yaml` | "o que tenho / meus planos / minha agenda / meus compromissos" de um dia ou de um período passam a ser `semana` (lista o dia com os planos guardados). `agenda` fica só para "o que vem a seguir / quanto falta". Formas novas sem dia ("quais meus planos" = hoje) e por período ("hoje à noite"). Mais coisas para planejar, com várias palavras ("prova de física", "reunião do projeto"). Mais perguntas fora do assunto: pedidos de recomendação, receitas, "o que é" de matérias, comandos para aparelhos, mensagens, dinheiro e futuro, trabalhos escolares, temas gerais. |
| `ia/gerador_corpus.py` | Gera as formas novas (`semana_hoje` e `semana_periodo`). Corrige "pra na sexta" para "pra sexta". Pesos novos das intenções: mais `semana`, `plano` e `desconhecida`. |
| `servidor/memoria.py` | A consulta respeita o período ("hoje à noite" mostra só a noite). Um plano só é proposto se a frase disser **quando** (hoje, amanhã, um dia, um período ou uma hora). Quando o trecho copiado começa com preposição ("de cálculo"), o servidor inclui a palavra anterior ("prova de cálculo"). |
| `servidor/respostas_modelo.py` | Com quase todas as palavras desconhecidas, as regras de reserva só respondem se acharem um assunto da Aura. Se acharem só "conselho" (que casa palavras soltas como "fazer"), a Aura recusa. |
| `coleta/leituras_sinteticas.py` + `params.yaml` | Treino sem os CSVs do ESP32: leituras simuladas, uma por minuto, com padrões plausíveis do quarto (`preparar.leituras: sinteticas`). Os CSVs reais ficam só com o autor. Com `raw`, o caminho de 01/12 continua igual. |
| `params.yaml` | `n_treino` passou de 6.000 para 9.000 e `passos` de 2.000 para 3.000, porque a gramática ficou maior. |
| `ia/treinar.py` | Três perguntas reais dos prints ("Amanhã quais meus compromissos??", "Hoje a noite tenho compromisso?" e "Hoje a noite") passaram de `agenda` para `semana`, por causa da nova divisão entre as duas intenções. |
| `tests/test_v11.py` | 26 testes das mudanças. Suíte inteira: 1.401 testes passando. |

O modelo continua sendo o mesmo tipo de rede, treinada do zero: 3 blocos, 4 cabeças e vetores de 64 números. O
vocabulário cresceu de 942 para 1.095 palavras, e os parâmetros, de 277.824 para 297.408.

## Treino (protocolo igual ao de 01/12)

A hipótese foi registrada antes do treino: "1e-2 e 3e-3 ficam a menos de 3 % uma da outra, e 1e-3 fica atrás".
Ela se confirmou.

| Experimento | Melhor perda de validação |
|---|---|
| lr 1e-2 | 0,1736 |
| **lr 3e-3 (escolhido)** | **0,1701** |
| lr 1e-3 | 0,1740 |

No teste reservado, aberto uma vez:

| Medida | 01/12 | 1.1 |
|---|---|---|
| Perda | 0,1739 | 0,1689 |
| Intenção (geração livre) | 98,0 % | 99,3 % |
| Ficha de memória exata | 81,8 % | 90,2 % |
| Fora do assunto nunca vistas recusadas | 85 % | 95 % |
| Perguntas reais dos prints | 24/24 | 23/24 |

Portão de qualidade (`ia/portao.py`): **APROVADO**.

O erro nas perguntas reais é "Pode me confirmar rotina de hoje para as 19?". O modelo entende como plano, mas o
servidor percebe que é pergunta e responde consultando a rotina (origem "consulta"). No site, a resposta sai certa.

## Bateria de aceitação (`notebooks/bateria_aura.py`)

Uma frase só conta como certa se acertar nas 12 rodadas (4 horários × 3 sementes). Há dois conjuntos de frases:

- **dev:** as frases do primeiro teste, usadas para achar os erros.
- **final** (`notebooks/perguntas_final.json`): escrito antes das correções e mantido fora do treino. Quatro frases
  do final coincidem com formas que já estavam na gramática de 01/12: "o que tem hoje?", "o que tenho amanhã?",
  "o que tem na quinta?" e "o que tenho na sexta?".

| Grupo | dev 01/12 | dev 1.1 | final 01/12 | final 1.1 |
|---|---|---|---|---|
| Rotina e planos de um dia | 21/37 | **37/37** | 14/25 | **24/25** |
| Próxima atividade | 6/6 | 6/6 | 4/4 | 4/4 |
| O que fazer agora | 3/3 | 3/3 | – | – |
| Fora do assunto (recusa) | 25/35 | **34/35** | 14/25 | **25/25** |
| Ensinar um plano e perguntar de novo | 0/3 | **3/3** | 2/4 | **4/4** |
| Gravou ou registrou algo sem confirmação | nada | nada | nada | nada |

Erros que ficaram:
- **"o que rola hoje?":** "rola" não está no vocabulário, e a Aura recusa a pergunta.
- **"como faço pra ficar rico?":** responde a atividade de agora, em vez de recusar. Não grava nada.

## Limites desta versão

- As faixas do sensor no treino vêm de leituras simuladas, e não das 5.627 leituras reais de 01/12.
- A bateria final tem 58 frases. Frases muito diferentes das que a Aura viu ainda podem errar.
- Continua sendo um protótipo em calibração, com uma única pessoa e uma única rotina.
