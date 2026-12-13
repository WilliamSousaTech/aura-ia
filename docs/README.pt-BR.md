# Aura — IA de rotina treinada do zero (ESP32 + Transformer em PyTorch)

A Aura é uma assistente pessoal de **nicho**: acompanha o ambiente do quarto (temperatura, umidade e luz medidas
por um ESP32) e a **rotina de estudo** do William. Ela conversa pelo celular, lembra planos, aulas e professores
que a pessoa ensina, e responde sempre com o aviso de **protótipo em calibração** e a incerteza do sensor.
O núcleo é um **Transformer decoder (estilo GPT) com pesos aleatórios no início**, treinado pelo autor em CPU.

> Manual técnico completo (fiação, firmware, Firebase, servidor, testes da página): [`docs/OPERACAO.md`](OPERACAO.md).

> **Rodar no Google Colab, sem instalar nada e sem senha:**
> [abrir `notebooks/aura_professor.ipynb`](https://colab.research.google.com/github/WilliamSousaTech/aura-ia/blob/aura-v1.1-professor/notebooks/aura_professor.ipynb).
> Conversa com o servidor real, roda a bateria de testes e, se quiser, treina o modelo do zero na CPU.
> O que mudou na versão 1.1: [`VERSAO_1_1.md`](VERSAO_1_1.md).

## 1. Problema e usuário
- **Usuário:** estudante (o próprio autor), pelo celular, em qualquer lugar.
- **Problema:** saber como está o ambiente onde estuda e dorme (calor, ar seco, pouca luz), o que fazer a respeito,
  e não perder a própria rotina (próxima atividade, aulas, professores, planos do dia).
- **Entrada:** uma frase (texto ou voz) + o contexto do momento (dia, hora, período, aviso dado, faixas do sensor).
- **Saída:** intenção, atividade provável, a **ficha** (o que dá para anotar) e uma resposta em português.
- **Métricas de sucesso:** perda/perplexidade no teste reservado; acerto da intenção contra baselines; acerto das
  12+6 perguntas reais dos prints; recusa de perguntas fora do assunto nunca vistas; ficha exata com nomes novos.

## 2. Dados (Big Data + Engenharia de Dados)
```mermaid
flowchart LR
  ESP[ESP32 + DHT11 + LDR<br/>1 leitura/min] --> FB[(Firebase RTDB<br/>/leituras /atividades<br/>/memoria /conversas)]
  CEL[Celular: relatos,<br/>conversas confirmadas] --> FB
  FB -- baixar_firebase --> RAW[data/raw<br/>CSV + JSONL<br/>imutável]
  RAW -- coleta/preparar.py<br/>validação --> PROC[data/processed<br/>limpo + qualidade.json]
  PROC -- gerador de corpus --> CUR[data/curated<br/>treino/validação/teste .jsonl<br/>+ manifest.json]
  CUR -- ia/experimentos.py --> MOD[modelo/ + reports/<br/>MLflow]
```
| V | No projeto |
|---|---|
| **Volume** | ~1.440 leituras/dia (4.427 em 3,1 dias no último download) e ~10 mil exemplos de conversa por treino. Cabe em memória: CPU basta. |
| **Velocidade** | Chegada contínua (1/min) no Firebase; **treino em lote (batch)**. Streaming não traz ganho: a resposta ao vivo já usa a leitura mais recente, e o modelo não precisa ser atualizado a cada minuto. |
| **Variedade** | Séries numéricas (CSV), eventos de atividade (CSV), conversas confirmadas (JSONL), rotina e gramática (YAML), JSON do Firebase, texto livre da pessoa. |
| **Veracidade** | DHT11 erra ±2 °C/±5 %; esquenta perto do ESP32; buracos de Wi-Fi; relatos podem estar errados (por isso a **confirmação antes de gravar**). Tudo medido em `data/processed/qualidade.json`. |
| **Valor** | Conforto e organização da rotina de estudo, com dicas e lembretes. |

- **Origem e permissão:** dados do próprio autor, no próprio quarto, uso acadêmico. **Não vão para o Git** (revelam a
  rotina de uma pessoa); ficam versionados localmente pelo **DVC**. O texto das respostas vem de uma gramática escrita
  pelos autores (`ia/gramatica.yaml`).
- **Camadas:** RAW nunca é alterado (o teste confere o hash). PROCESSED remove inválidas, NaN, fora de faixa
  (0–60 °C, 0–100 %, LDR 0–4095), duplicadas e conta buracos/saltos. CURATED gera os exemplos e o `manifest.json`
  (hash SHA-256 dos brutos, contagens por parte e por intenção, 5 Vs, limitações).
- **Split sem vazamento:** **cronológico** (70 % mais antigo = treino, 15 % validação, 15 % mais recente = teste);
  exemplos simulados de cobertura só no treino; **vocabulário montado só com o treino**; nomes, lugares e matérias
  do teste de memória e 20 perguntas fora do assunto **nunca aparecem no treino**.

## 3. Baseline
Calculados no mesmo teste reservado (`ia/treinar.py: baselines`):
- **Intenção mais frequente** e **intenção por palavras-chave** (o sistema de regras da versão 1).
- **Atividade mais frequente** e **atividade só pela rotina** (sem olhar a frase).
- **Perda de um chute uniforme:** ln(tamanho do vocabulário) ≈ 6,6.

## 4. Arquitetura neural (`ia/modelo.py`)
Transformer causal, só decoder: embedding de token (V×64) + embedding de posição (112×64) → **3 blocos**
[LayerNorm → atenção multi-cabeça (4 cabeças de 16, máscara causal) → residual → LayerNorm → MLP 64→256→64 com
GELU → residual] → LayerNorm → cabeça linear (64×V). **≈ 250 mil parâmetros**, todos começando aleatórios.

Sequência (`ia/sequencia.py`): `<bos> contexto(8) <usuario> frase <intencao>` é a entrada; a saída gerada é
`i_intenção <atividade> a_atividade <ficha> f_… <cN>… <resposta> palavras… <eos>`.
- **Ficha + ponteiros:** palavras novas ("igreja", "Gabriel") não estão no vocabulário; a rede aprende a **apontar a
  posição** delas (`<c5>` = 6ª palavra) e o servidor copia a palavra original — uma rede de ponteiros simples,
  treinada com nomes trocados por `<unk>` para aprender a apontar em vez de decorar.
- **Marcadores:** números e fatos nunca são inventados pela rede: ela escreve `<temp>`, `<umid>`, `<prox>`,
  `<tempo>`, `<evento>`, `<fato>`, `<info>` e o servidor coloca o valor real. Uma trava proíbe marcador sem valor.

**O que é rede e o que é aplicação** (exigência do Super Tutorial):

| Rede neural (pesos treinados) | Engenharia de aplicação (código, sem pesos) |
|---|---|
| intenção, atividade, ficha (dia, período, hora, ponteiros), escolha das palavras da resposta | leitura do sensor, cópia das palavras apontadas, memória no Firebase, consulta de aulas/professores, formatação de datas, regras de reserva |

## 5. Treinamento (`ia/treinar.py`)
`forward → loss → backward → optimizer.step()` (função `treinar`, comentado linha a linha):
cross-entropy **só nos tokens de saída** (máscara), **AdamW** (β 0,9/0,99, weight decay 0,01), lr com aquecimento
de 100 passos e queda em cosseno até 10 %, **corte de gradiente em 1,0**, dropout 0,1, lote 64, 2000 passos,
avaliação na validação a cada 200 passos, **checkpoint = melhor validação**, parada antecipada (paciência 6),
semente 42. Hardware: CPU (≈ 13 min por experimento no notebook do autor).

## 6. Experimentos (MLflow)
`ia/experimentos.py` roda os experimentos de `params.yaml` com os **mesmos dados e a mesma semente**, mudando só a
variável da hipótese (**taxa de aprendizado 1e-2 × 3e-3 × 1e-3**), registra cada um no **MLflow** (parâmetros,
curva por passo, hash dos dados), **escolhe pela validação** e só então abre o **teste, uma vez**.
Resultados: `reports/experimentos.md` (tabela), `reports/curvas.png` (treino × validação), painel do MLflow:
```
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000      # http://127.0.0.1:5000
python -m ia.exportar_mlflow                                       # reports/mlflow_runs.csv e .json (evidência no Git)
```

## 7. Avaliação
- **Teste reservado** (o mais recente no tempo): perda, perplexidade, intenção, atividade, frases que terminam
  sozinhas, respostas distintas, marcadores corretos **sem a trava**, ficha exata com nomes nunca vistos.
- **Regressão com perguntas reais** dos prints do celular (26/11 e 28/11) e **20 perguntas fora do assunto**.
- **Análise de erros:** `reports/erros.md` (erros reais do modelo escolhido, com hipótese).
- **Portão de qualidade** (`ia/portao.py`): o modelo só vai para o site se a perda < 0,5, a intenção vencer as
  palavras-chave, ≥ 95 % das frases terminarem sozinhas e ≥ 99 % dos marcadores estiverem certos sem a trava.

Último treino com dados reais antes da memória (versão 2, 28/11): perda no teste **0,181** (chute: 6,59), intenção
**98,3 %** (palavras-chave 48,2 %), perguntas reais **100 %**, fora do assunto recusadas **85 %**. Os números da
versão atual ficam em `reports/metricas.json` depois de `dvc repro`.

## 8. MLOps
| Ferramenta | Para quê |
|---|---|
| **Git** | Código, histórico de commits, README. Dados e segredos ficam fora (`.gitignore`). |
| **DVC** (`dvc.yaml`, `params.yaml`) | Pipeline `preparar → experimentos`; versiona `data/raw`, PROCESSED e CURATED sem colocá-los no Git; `dvc repro` só refaz o que mudou; `dvc metrics show` e `dvc plots`. |
| **MLflow** | Cada experimento vira uma run com parâmetros, curva, hash do dataset e artefatos (relatório, curvas, manifesto). |
| **Testes** (`pytest`, 1.300+) | Dados (esquema, faixas, split sem vazamento, RAW imutável), shapes e gradientes do modelo, paridade PyTorch × NumPy, geração, ficha, memória, API, segurança. |
| **Docker** | `Dockerfile.servidor` (inferência só com NumPy), `Dockerfile.treino` (pipeline), `Dockerfile.mlflow` (painel); serviço `demo` sobe o servidor com o modelo treinado sem precisar do Firebase. |
| **CI/CD** | `testes.yml`: a cada push roda o pytest (com PyTorch), constrói as três imagens e pergunta ao modelo dentro do container. `treinar.yml`: treina todo dia, passa no portão e publica na Vercel; `/saude` para monitoramento. |
| **Dependências** | Versões exatas (`==`) nos três `requirements*.txt`, testadas juntas e compatíveis com Python 3.11 a 3.13. |

## 9. Como executar
```powershell
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-treino.txt dvc
python -m pytest -q                                  # testes
python -m coleta.baixar_firebase                     # RAW (pede chave, e-mail e senha do Firebase)
dvc init --no-scm; dvc add data/raw                  # uma vez (no repositório Git: só  dvc init)
dvc repro                                            # preparar + 3 experimentos + teste reservado
dvc metrics show                                     # métricas do escolhido
mlflow ui --backend-store-uri sqlite:///mlflow.db    # painel dos experimentos
python -m ia.portao modelo\relatorio.json            # portão de qualidade
npx vercel --prod                                    # publica o site (inferência em NumPy)
```
Com Docker: `docker compose --profile treino up -d mlflow`, `docker compose --profile treino run --rm treino`,
`docker compose up --build servidor` (site em http://localhost:8000, MLflow em http://localhost:5000).

**Avaliar o modelo treinado sem as credenciais do Firebase** (modo demonstração: o mesmo servidor e o mesmo
`modelo/pesos.npz`, com uma leitura de sensor de exemplo; nada é gravado):
```powershell
docker compose --profile demo up --build demo        # site em http://localhost:8001 (senha: demonstracao)
python -m servidor.demo "oi aura" "qual a temperatura do quarto?"   # ou direto no terminal, sem Docker
```
Cada resposta mostra `origem_resposta`: `"modelo"` = Transformer treinado; `"provisorio"` = regras de reserva.

## 10. Limitações e uso responsável
- É uma IA **de nicho**: não tem conhecimento geral; perguntas fora do assunto são recusadas (com sugestão de busca).
- O texto de treino vem de uma gramática; a variedade é de combinação, não de conhecimento novo.
- Poucos dias de dados: horários raros da semana quase não aparecem no teste.
- O acerto da atividade é parcialmente circular (o rótulo vem da rotina e dos relatos).
- DHT11 tem erro de ±2 °C/±5 % e esquenta perto do ESP32; respostas mostram essa incerteza.
- Memória e relatos só são gravados com **confirmação**; dados pessoais nunca vão para o Git; a página exige senha.
- **Não usar** para decisões de saúde, segurança ou qualquer coisa além de conforto e organização pessoal.

## 11. Equipe
William Sousa — dados, hardware (ESP32), modelo, MLOps e aplicação. Desenvolvido com apoio de um assistente de IA (Claude)
para programar; o treino, os dados e as decisões são do autor.
