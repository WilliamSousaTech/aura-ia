# Operação detalhada (hardware, Firebase, servidor, testes da página)

> Este é o manual técnico completo. O resumo para avaliação está no README.md.

Estado: **coleta autônoma para o Firebase** (`coletor_wifi`) funcionando; **Etapa 2 (Transformer do zero em PyTorch, pasta `ia/`)** e **Etapa 3 (servidor + site com voz)** implementadas e testadas; falta treinar com os dados reais, publicar e testar no celular. A explicação matemática para a apresentação está no documento "Como a IA foi treinada: a matemática explicada".

## Estrutura
```
esp32_genai/
├── firmware/coletor_esp32/coletor_esp32.ino   # sketch (a pasta tem o mesmo nome do .ino, exigência da Arduino IDE)
├── coleta/
│   ├── protocolo.py   # lê e valida as linhas do ESP32 (sem I/O)
│   ├── regras.py      # categorias (amena/quente...) e sugestão de resposta (sem I/O)
│   └── coletor.py     # porta serial, perguntas no terminal e CSV
├── config.yaml        # limiares das categorias
├── data/raw/          # dataset_sensores.csv aparece aqui
├── tests/test_coleta.py
├── web/index.html     # página de conversa (celular e PC); fala com o servidor pelo contrato abaixo
├── tests/web/         # teste da página: servidor de mentira + Chrome sem tela (opcional, precisa de Node)
├── servidor/          # app.py (rotas e senha), estado.py, firebase_rest.py, respostas_regras.py (reserva por regras),
│                      # modelo_numpy.py (o Transformer em NumPy) e respostas_modelo.py (usa o modelo; volta às regras se algo falhar)
├── ia/                # Etapa 2: contexto.py, texto.py, vocab.py, sequencia.py, gramatica.yaml (frases de treino, editável),
│                      # gerador_corpus.py, modelo.py (PyTorch), treinar.py, gerar.py (escolha da próxima palavra), pesos.py
├── modelo/            # saída do treino: pesos.npz, vocab.json, config.json, relatorio.json (o servidor lê esta pasta)
├── Dockerfile.treino  Dockerfile.servidor  docker-compose.yml  .env.example
├── requirements.txt (PC) · requirements-treino.txt (PyTorch CPU) · requirements-servidor.txt (só NumPy, sem PyTorch)  pytest.ini
```

## Ligações (tudo no 3V3, nunca no VIN/5V)
| Peça | ESP32 |
|---|---|
| OLED SDA / SCL | GPIO21 / GPIO22 |
| DHT11 DATA | GPIO4 |
| LDR módulo AO | GPIO34 |
| Potenciômetro (meio) | GPIO35 (pontas em 3V3 e GND) |
| Sensor IR OUT | GPIO27 |
| Botão | GPIO14 e GND |
| LEDs (resistor 220 Ω) | verde GPIO25, amarelo GPIO26, vermelho GPIO33 |

## Passo a passo
1. Arduino IDE: instale o pacote de placas **esp32** (Espressif) e as bibliotecas **DHT sensor library**, **Adafruit Unified Sensor**, **Adafruit GFX Library**, **Adafruit SSD1306**.
2. Abra `firmware/coletor_esp32/coletor_esp32.ino`, placa **ESP32 Dev Module**, envie.
3. **Teste de bancada:** Monitor Serial em 115200. Deve aparecer `# coletor_esp32 v1 pronto` e uma linha `D,...` a cada 2 s. Confira:
   - passar a mão sobre o LDR muda o 5º campo;
   - girar o potenciômetro muda o 6º campo e o `nivel` (1 a 5) e troca o LED (verde 1-2, amarelo 3, vermelho 4-5);
   - passar a mão no sensor IR muda o último campo para 1;
   - o OLED mostra tudo isso.
4. **Feche o Monitor Serial** e, no PC (pasta raiz do projeto):
   ```
   pip install -r requirements.txt
   python -m coleta.coletor --listar
   python -m coleta.coletor --porta COM3
   ```
5. Gire o potenciômetro para o **nível do ambiente** (1 ótimo ... 5 crítico), aperte o botão, digite a pergunta (Enter = "Como está o ambiente?") e a resposta (Enter = aceita a sugestão, `x` = descarta). O OLED mostra `Salvo #N`.

## Se algo não bater
- **Monitor Serial mostra lixo:** velocidade diferente de 115200.
- **Python diz que a porta está ocupada:** o Monitor Serial da IDE ainda está aberto.
- **LDR parece invertido** (mais luz = número menor): `invertido: true` em `config.yaml`.
- **Sensor IR com 1 quando livre:** mude `IR_ATIVO_BAIXO` para `false` no sketch.
- **OLED não acende:** confira SDA/SCL; alguns módulos usam o endereço `0x3D`.
- **`nan` no DHT11:** é comum na primeira leitura; espere 2 s e aperte de novo.

## Modo autônomo: ESP32 -> Wi-Fi -> Firebase (`firmware/coletor_wifi/`)
O ESP32 fica ligado sozinho e grava 1 leitura por minuto em `/leituras/<timestamp UTC>` no Realtime Database:
`{"ts":..., "temp_c":..., "umid_pct":..., "ldr":...}`. Sem botão, sem PC. O `ldr` já vem invertido (mais luz = número maior).

1. Console do Firebase: Realtime Database criado, Authentication com **E-mail/senha** ativo, um usuário só para o ESP32 e estas regras publicadas:
   `{ "rules": { ".read": "auth != null", ".write": "auth != null" } }`
2. Em `firmware/coletor_wifi/`, copie `segredos_exemplo.h` para **`segredos.h`** e preencha: Wi-Fi 2,4 GHz, chave de API da Web (Configurações do projeto > Geral), e-mail e senha do usuário, host do banco. Nunca compartilhe o `segredos.h`.
3. Arduino IDE: abra `coletor_wifi.ino` (placa ESP32 Dev Module) e grave. Bibliotecas: as mesmas do modo manual. O Wi-Fi e o HTTPS já vêm no pacote da placa.
4. Monitor Serial (115200). Esperado, nesta ordem: `# WiFi ok, IP ...`, depois de ~10 s `# amostra ts=... T=... U=... LDR=...`, `# login ok (token vale 3600 s)` e `# enviadas 1 | fila=0`. Os dados aparecem no console, aba Dados, em `leituras`.
5. LEDs: verde = tudo enviado, amarelo = conectando ou fila com leituras, vermelho = sem Wi-Fi ou 10 min sem enviar.

Se o Wi-Fi cair, até 60 leituras ficam na memória e são reenviadas. Sem envio por 30 min, o ESP32 reinicia sozinho.
Mensagens de erro comuns no Serial: `login falhou: HTTP 400 (INVALID_LOGIN_CREDENTIALS)` (e-mail ou senha errados), `(OPERATION_NOT_ALLOWED)` (E-mail/senha não ativado no Authentication), `envio falhou: HTTP 401` (regras ou token), `WiFi sem conexao` (nome/senha ou rede 5 GHz).
O HTTPS usa `setInsecure()` (não confere o certificado): aceitável para MVP em rede de confiança.

## Baixar os dados do Firebase para CSV (`coleta/baixar_firebase.py`)
Na pasta do projeto: `python -m coleta.baixar_firebase`
- Pede a chave de API da web, o e-mail e a senha do usuário do ESP32 (a senha não aparece na tela). Para não digitar sempre, defina `FIREBASE_API_KEY`, `FIREBASE_EMAIL` e `FIREBASE_SENHA` na sessão do terminal. Nada é gravado em arquivo.
- Grava em `data/raw/leituras.csv` (colunas `ts_utc,data_hora_local,temp_c,umid_pct,ldr`). A hora local é UTC-3 (Fortaleza) só para conferência; o dado de verdade é o `ts_utc`.
- É incremental: cada execução baixa só o que chegou depois da última linha do CSV. `--completo` baixa tudo de novo e mescla (o que já está no CSV é mantido).
- Leituras inválidas (fora de faixa, chave diferente do `ts`, relógio errado) são descartadas e contadas no resumo. Buracos maiores que 90 s são só **sinalizados**; nenhum valor é inventado.
- Também baixa os **relatos de atividade** (o que você disse ao celular, gravado em `/atividades`) para `data/raw/atividades.csv` (colunas `ts_utc,atividade`; `--saida-atividades` muda o caminho). Eles entram no treino com o horário em que foram ditos. Se essa parte falhar (por exemplo, regra do banco), as leituras já estão salvas e o aviso aparece no terminal.
- Mensagens de erro nunca mostram senha nem token. Exemplos: `login falhou: HTTP 400 (INVALID_LOGIN_CREDENTIALS)`, `leitura falhou: HTTP 401 (Permission denied)`.

## Rotina e atividade atual (`rotina.yaml` + `coleta/rotina.py`)
A rotina semanal fica em `rotina.yaml`, em blocos (`dias`, `inicio`, `fim`, `atividade`). O Python usa ela para saber o que está acontecendo agora e o que vem a seguir ("faculdade em 25 min"), e isso entra no contexto do modelo. **A rotina não fica decorada no modelo**: trocar um horário não exige retreinar.
- **Horários sempre entre aspas** (`"13:30"`). Sem aspas o YAML lê 13:30 como o número 810, e o programa recusa o arquivo com uma mensagem explicando.
- `dias`: `"seg-sex"`, `"sab,dom"`, `"sab-seg"` (dá a volta na semana) ou uma lista. `atividade`: minúsculas, números e `_`.
- Um bloco pode atravessar a meia-noite (`"22:00"` até `"05:00"`). Blocos do mesmo dia não podem se sobrepor. O que não está listado é `livre`.
- Os avisos dados na página (`ts_utc`, `atividade`) valem por `aviso_validade_h` horas ou até o próximo bloco da rotina começar, o que vier primeiro. Fim de bloco não cancela aviso.
- Usa o fuso fixo UTC-3 (Fortaleza). Use nomes genéricos nas atividades se for compartilhar o projeto (a igreja, por exemplo, é dado sensível pela LGPD: use `compromisso`).

## Página de conversa (`web/index.html`)
Um arquivo só (HTML + CSS + JS, sem bibliotecas nem internet). Mostra a linha do dia com a rotina e a hora atual, as leituras (temperatura, umidade, luz) e a idade da última leitura, a conversa, atalhos de pergunta e os botões **"Estou: trabalho / faculdade / academia..."** para avisar o que você está fazendo (isso vira o `aviso` da rotina).
- **Ver a tela agora, sem servidor:** abra o arquivo direto no navegador (ou `?demo=1`). Aparece uma faixa "Modo demonstração": valores de exemplo e resposta de mentira, claramente rotulada como "não é a IA".
- **Modo real:** o servidor (`servidor/app.py`) entrega esta página e a API na mesma origem. A página nunca guarda senha nem chave do Firebase: quem fala com o Firebase é o servidor.
- **Voz:** ler a resposta em voz alta funciona em qualquer navegador moderno. **Falar a pergunta** (Web Speech API) só funciona em conexão segura (HTTPS ou `localhost`); no celular, por HTTP simples, o botão do microfone fica desligado com uma explicação e dá para usar o ditado do teclado.
- Todo texto vindo do servidor entra na tela como texto puro (nada é interpretado como HTML).
- Cada resposta mostra de onde veio: `modelo` (treinado do zero), `provisorio` (regras, enquanto o modelo não existe) ou `demonstracao`, mais a nota de incerteza quando o servidor a enviar. O rodapé avisa que é protótipo em calibração (DHT11 erra cerca de 2 °C).

### Contrato da API (o que o servidor precisa devolver)
| Chamada | Corpo | Resposta (JSON) |
|---|---|---|
| `GET /estado` | | `leitura`: `{ts, temp_c, umid_pct, ldr, ha_segundos, luz_texto "baixa"\|"média"\|"alta", incerteza {temp_c, umid_pct}}` ou `null` (campos do sensor podem ser `null`); `contexto`: `{hora_local "HH:MM", atividade, origem "aviso"\|"rotina"\|"livre", proxima, minutos_ate_proxima}` (os mesmos campos de `contexto_rotina`); `linha_do_dia`: `[{inicio "HH:MM", fim "HH:MM", atividade}]` (um bloco por faixa contínua, fim de meia-noite como `"24:00"`); `atividades`: lista de atividades que viram botões; `aviso`: texto de protótipo em calibração |
| `POST /perguntar` | `{"texto": "..."}` | `{resposta, origem_resposta "modelo"\|"provisorio", incerteza, intencao}` (`intencao` é uma de: vazio, saudacao, historico, conselho, rotina, temperatura, umidade, luz, ambiente, desconhecida) |
| `POST /atividade` | `{"atividade": "academia"}` | `{"ok": true}` |
- Erros: qualquer status 4xx/5xx com `{"detalhe": "mensagem curta em português"}`; a página mostra essa mensagem e devolve a pergunta para a caixa de texto. Códigos usados: 401 senha, 413 corpo maior que 8 KB, 422 pedido inválido (pergunta vazia ou com mais de 1000 caracteres, atividade desconhecida), 503 Firebase fora do ar ou servidor sem configuração, 500 erro nosso.
- Acesso: todas as rotas, menos `GET /saude`, pedem senha (HTTP Basic; só a senha conta, o usuário digitado é ignorado). O navegador pergunta ao abrir a página e reenvia sozinho.
- Campos de leitura podem vir `null` (falha do sensor): a página mostra `--`.
- A página consulta `/estado` a cada 15 s (só com a aba visível) e tem limite de 25 s por pergunta e 8 s por consulta de estado.

### Testar a página (opcional)
```
npm install puppeteer-core            # uma vez
python tests/web/mock_servidor.py 8765 &
node tests/web/teste_pagina.js        # CHROME_PATH=... se o Chrome não estiver em /usr/bin/google-chrome
```
São 69 verificações: carga, pergunta por atalho e por texto, voz (microfone e fala simulados), chips de atividade, texto malicioso, servidor com erro ou lento, leitura antiga ou nula, modo demonstração, claro/escuro e telas de 320 a 1280 px. As capturas de tela ficam numa pasta temporária que o teste imprime no final.

## A IA (`ia/`): Transformer do zero, treino e uso
Uma rede estilo GPT (decoder-only, 3 blocos, 4 cabeças, vetores de 64 números, ~195 mil parâmetros) treinada do zero em PyTorch, sem nenhum peso pré-treinado. Ela recebe um contexto em palavras (dia, hora, estado do sensor, faixas de temperatura/umidade/luz, o que a pessoa disse) e gera, nesta ordem: a **intenção**, a **atividade** provável (com probabilidade) e a **resposta**, palavra por palavra. Números medidos nunca entram na rede: ela escreve `<temp>` ou `<umid>` e o servidor coloca o valor real.
- **Texto de treino** (`python -m ia.gerador_corpus --amostras 12` mostra exemplos): as leituras reais definem os contextos; a atividade vem da `rotina.yaml` e dos relatos reais (`data/raw/atividades.csv`, baixado junto com as leituras); as frases vêm de `ia/gramatica.yaml`, que você pode editar para ensinar frases suas. Divisão **cronológica** 70/15/15 (treino/validação/teste congelado), vocabulário só do treino, degradação do sensor simulada.
- **Treinar** (CPU): `pip install torch --index-url https://download.pytorch.org/whl/cpu` e depois `python -m ia.treinar` (lê `data/raw/leituras.csv`, grava `modelo/`; `--passos 4000` treina mais). Imprime perda e perplexidade no teste, acerto de intenção/atividade, testes de geração livre e comparação com baselines (atividade mais frequente, só pela rotina, intenção por palavras-chave).
- **Honestidade das métricas:** o acerto da atividade é circular (o rótulo vem da rotina e da gramática); só relatos reais dão uma medida independente. Com poucos dias de dados o teste é curto. Diga isso na apresentação.
- **Servidor sem PyTorch:** `servidor/modelo_numpy.py` roda o mesmo Transformer em NumPy (um teste compara com o PyTorch). `respostas_modelo.py` usa o modelo e volta às regras se a pasta `modelo/` não existir, a confiança da intenção for menor que 35 %, a frase não terminar ou houver erro. Registra a atividade no Firebase só se a intenção for "relato" com confiança ≥ 60 % e a atividade ≥ 70 %.
- **Docker** (opcional): `docker compose run --rm treino` treina com `data/raw/leituras.csv`; `docker compose up --build servidor` sobe o site e a IA em `http://localhost:8000` (copie `.env.example` para `.env` e preencha; o `.env` nunca vai para o Git). Sem o Firebase, `docker compose --profile demo up --build demo` sobe o mesmo servidor com o modelo treinado em `http://localhost:8001` (senha `demonstracao`; leitura de sensor de exemplo, nada é gravado). O workflow `.github/workflows/testes.yml` (aba Actions) constrói as três imagens a cada push, sobe o servidor em modo demonstração e confere que `/perguntar` responde pelo modelo (`origem_resposta = "modelo"`).

## Treino automático na nuvem (GitHub Actions) e site (Vercel)
O site fica na Vercel (`app.py` na raiz só aponta para `servidor/app.py`; `.vercelignore` deixa de fora `.venv`, dados, testes e firmware, e manda a pasta `modelo/`). Todo dia às 03:17 (Fortaleza), ou quando você toca em **Actions → Treinar e publicar → Run workflow** no GitHub (funciona pelo celular), o fluxo `.github/workflows/treinar.yml`:
1. baixa do Firebase todas as leituras e os relatos de atividade;
2. treina o Transformer do zero (CPU, cerca de 10 min);
3. passa no **portão de qualidade** (`python -m ia.portao modelo/relatorio.json`): perda no teste < 0,5, intenção pelo menos tão boa quanto as palavras-chave, ≥ 95 % das frases terminam sozinhas, marcadores corretos sem a trava ≥ 99 %. O acerto da atividade não conta (é circular);
4. só se aprovado, publica o modelo novo no site. Reprovado, o site continua com o anterior. O relatório de cada treino fica guardado na execução (Artifacts).
Segredos do repositório (Settings → Secrets and variables → Actions): `FIREBASE_API_KEY`, `FIREBASE_EMAIL`, `FIREBASE_SENHA`, `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`. Nenhum deles fica no código. Na nuvem o download é sempre completo: apague do Firebase as leituras de teste, senão elas entram no treino.

## Servidor (`servidor/`)
Ordem de construção, um arquivo por vez, cada um com testes: `estado.py` -> `firebase_rest.py` -> `respostas_regras.py` -> `app.py` -> `modelo_numpy.py` -> `respostas_modelo.py` (todos feitos) -> publicação (falta).
- **`estado.py`** monta o corpo de `GET /estado` (leitura formatada, contexto da rotina, linha do dia, botões). Lógica pura: não lê relógio, rede nem arquivo. Quem chama passa `agora` **com fuso** (`datetime.now(FUSO_LOCAL)`); sem fuso dá `ValueError`, para um erro de relógio não passar em silêncio.
- Campos do sensor `None`/`NaN`/infinito viram `null` (JSON estrito não aceita `NaN`). Relógio do ESP32 adiantado dá `ha_segundos = 0`, nunca negativo. O texto da luz usa o mesmo limiar e a mesma inversão de `coleta/regras.py` (um teste compara as duas).
- `atividades_validas(rotina)` lista os avisos aceitos (botões padrão mais as atividades da rotina); `app.py` a usa para recusar `POST /atividade` com nome desconhecido.
- **`firebase_rest.py`** é o cliente do Firebase do servidor (só biblioteca padrão): `ultima_leitura()`, `avisos_recentes(desde_ts, validas)` e `registrar_atividade(nome, validas)`. Os avisos ficam em `/atividades/<ts_utc>` = `{"atividade": "academia"}`, com o relógio do servidor. O token é guardado e renovado com 50 minutos; em qualquer 401 ele faz um novo login e repete **uma** vez (o banco usa 401 também para "Permission denied"). Limite de 8 s por pedido. Entradas estragadas em `/atividades` são ignoradas e nenhum erro, `repr` ou log mostra chave, senha ou token.
- **`respostas_regras.py`** responde `POST /perguntar` enquanto o Transformer não está treinado (`origem_resposta = "provisorio"`). Lógica pura e determinística: acha a intenção por palavras-chave (sem acento, até 300 caracteres) e monta a frase com as leituras, a rotina e os conselhos de `coleta/regras.py` (com calor sempre entra "beber água"). Regras de honestidade: sem leitura, ou leitura com mais de 30 min, ele diz isso e **não dá número**; leitura com mais de 3 min ganha o aviso da idade; sensor com falha é dito pelo nome; "normal para esta hora", resumo do dia e previsão respondem que ainda não sabem (precisam de dias de histórico); a pergunta do usuário nunca volta no texto da resposta; a incerteza do DHT11 (±2 °C e ±5 %) acompanha toda resposta que usa o sensor. Depois do treino ele continua útil como "professor" (gera os textos de treino a partir das leituras) e como comparação com o modelo.
- **`app.py`** (FastAPI) só liga as peças: rotas `/saude`, `/`, `/estado`, `/perguntar`, `/atividade`. Fecha por padrão: sem `SENHA_ACESSO` (mínimo 8 caracteres) todas as rotas protegidas respondem 503 em vez de ficar abertas. Nada é lido ao importar: `config.yaml`, `rotina.yaml` e as variáveis do Firebase são carregados na primeira chamada, e uma falha vira 503 em português (nunca uma pilha de erro). Não guarda estado entre chamadas (os avisos ficam no Firebase). `/docs` e `/openapi.json` ficam desligados. A página recebe uma política de segurança (CSP) que só deixa falar com o próprio servidor. Respostas de erro nunca levam senha, token, chave nem a pergunta, e a pergunta não vai para o log. `criar_app(responder=...)` é o ponto onde o Transformer entra depois.
- Rodar local (PowerShell, na pasta do projeto; a senha e as chaves ficam só nesta janela):
  ```
  $env:SENHA_ACESSO = "uma-senha-com-8-ou-mais-caracteres"
  $env:FIREBASE_API_KEY = "..."; $env:FIREBASE_EMAIL = "..."; $env:FIREBASE_SENHA = "..."
  python -m servidor.app        # http://127.0.0.1:8000  (o navegador pede a senha; o usuário pode ser qualquer um)
  ```
  O microfone do navegador só funciona em HTTPS ou em `localhost`; no celular, só depois de publicar (a Vercel dá HTTPS).
- Variáveis de ambiente do servidor: `SENHA_ACESSO`, `FIREBASE_API_KEY`, `FIREBASE_EMAIL`, `FIREBASE_SENHA` (e, opcional, `FIREBASE_HOST`). Recomendado: um usuário do Firebase só para o servidor, separado do usuário do ESP32.
- Plano de hospedagem: nuvem (Vercel), porque o PC fica desligado na faculdade. O treino é em PyTorch no PC; no servidor o mesmo modelo roda em NumPy com os pesos exportados (um teste compara as duas saídas). Credenciais do Firebase e a senha de acesso ficam só em variáveis de ambiente.

## Testes
`python -m pytest -q` (1219 testes com PyTorch instalado: protocolo, regras, CSV, o loop com uma serial falsa, o download do Firebase (leituras e relatos) com HTTP simulado, a rotina, o estado do servidor, o cliente Firebase do servidor, as respostas por regras, as rotas do servidor, o texto de treino, o Transformer em PyTorch e em NumPy (com teste de paridade), o treino, as respostas do modelo e, se houver g++, as funções puras do firmware modo Wi-Fi). Sem PyTorch, os testes que dependem dele são pulados. Testes de mutação (quebrar o código de propósito e ver se algum teste falha) foram feitos em trechos-chave dos módulos novos. O teste da página (acima) é separado porque precisa de Node e Chrome.
