<div align="center">

# Aura

**A routine assistant trained from scratch on real IoT data from my own room.**

A small GPT-style Transformer (277,824 parameters, no pretrained weights) that reads an ESP32 sensor,<br>
my weekly routine and a short message from my phone, and answers *“what should I do now?”*

[![Tests and Docker](https://github.com/WilliamSousaTech/aura-ia/actions/workflows/testes.yml/badge.svg)](https://github.com/WilliamSousaTech/aura-ia/actions/workflows/testes.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-pipeline-13ADC7?logo=dvc&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![ESP32](https://img.shields.io/badge/ESP32-IoT-E7352C?logo=espressif&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WilliamSousaTech/aura-ia/blob/aura-v1.1-professor/notebooks/aura_professor.ipynb)

[How it works](#how-it-works) · [Results](#results) · [MLOps](#mlops-lifecycle) · [Run it](#quick-start) · [Model card](docs/MODEL_CARD.md) · [Data card](docs/DATA_CARD.md) · [Roadmap](docs/ROADMAP.md) · [Português](docs/README.pt-BR.md)

<img src="docs/assets/aura-demo.gif" alt="Aura answering on a phone: what to do now, saving an exam plan, and refusing an off-topic question" width="300">

</div>

## Highlights

| | |
|---|---|
| 🧠 **Trained from scratch** | Transformer decoder written in PyTorch: random weights → 98.0 % intent accuracy on a held-out, time-based test set (keyword baseline: 36.8 %). |
| 📡 **Real IoT data** | 5,627 readings from an ESP32 (DHT11 + LDR) over 7.7 days, one per minute, streamed to Firebase. |
| 🧱 **Data engineering** | Incremental, idempotent ingestion → RAW / PROCESSED / CURATED layers, quality rules, chronological split, versioned dataset with hashes. |
| 🔁 **End-to-end MLOps** | DVC pipeline, MLflow experiment tracking, quality gate, ~1,370 tests, GitHub Actions CI, Docker Compose, FastAPI served on Vercel. |
| 📊 **Sensor dashboard** | `/painel`: a week of room temperature, humidity and light, a light heatmap by weekday × hour, and the climate of the room during each activity of the routine. Hand-drawn SVG, no chart library. |
| 🩺 **Proven in real use** | A bug found on my phone at 11:15 was fixed, tested, retrained and redeployed by 12:36 the same day ([case study](#case-study-a-bug-fixed-and-retrained-in-one-morning)). |

## How it works

```mermaid
flowchart LR
    subgraph Data["Data (Big Data + Data Engineering)"]
        ESP["ESP32<br/>DHT11 + LDR"] -->|1 reading / min| FB[("Firebase<br/>Realtime DB")]
        PH["Phone<br/>web app"] -->|activity, confirmed plans| FB
        FB -->|incremental ingestion| RAW["RAW<br/>versioned by DVC"]
        RAW -->|validate| PROC["PROCESSED<br/>quality report"]
        PROC -->|build examples| CUR["CURATED<br/>JSONL + manifest"]
    end
    subgraph Model["Model (MLOps)"]
        CUR --> TR["dvc repro<br/>3 PyTorch runs"]
        TR --> MLF[("MLflow")]
        TR --> GATE{"Quality<br/>gate"}
        GATE -->|pass| W["weights.npz"]
        W --> API["FastAPI<br/>NumPy inference<br/>Vercel · Docker"]
    end
    API <--> PH
    FB -. latest reading .-> API
```

Every answer is **generated token by token** by the model. The input is 8 context tokens plus the user’s message; the output is the intent, the activity, an optional memory record and the reply:

```text
<bos> d_thu h19 p_night r_none s_ok t_very_hot u_comfortable l_high
<user> what should i do now ?
<intent> i_now <activity> college <record> <reply> It’s college time. The room is <temp> … <eos>
```

The server only fills markers such as `<temp>` with the **real sensor value**, so the model never invents numbers. Names the model has never seen (“calculus exam”) are stored through **copy pointers** (`<c0>…<c13>`), a small pointer-network trick.

*(Tokens shown in English for readability; the model works in Portuguese.)*

| Component | Details |
|---|---|
| Architecture | Decoder-only Transformer: token + position embeddings → 3 blocks (4-head causal attention, GELU MLP, residuals, LayerNorm) → LM head |
| Size | 277,824 parameters · vocabulary 942 · context 112 tokens |
| Loss | Masked cross-entropy, only on the generated part (context and user message are inputs) |
| Training | AdamW, warm-up + cosine LR, gradient clipping, best checkpoint by validation, 2,000 steps on CPU (~14 min per run) |
| Serving | Weights exported to `.npz`, forward pass re-implemented in NumPy (PyTorch doesn’t fit a Vercel function); a test proves both give the same logits |

## Results

Held-out test set, opened **once**, only for the model chosen on validation (training of 01 Dec 2026):

| Metric | Aura | Baseline |
|---|---:|---:|
| Test loss (cross-entropy) | **0.1739** | 6.848 (uniform guess, ln 942) |
| Perplexity | **1.19** | 942 |
| Intent accuracy (free generation) | **98.0 %** | 36.8 % keywords · 17.0 % majority class |
| Activity accuracy | **100 %** | 36.0 % routine lookup |
| Real questions from my phone (never in training) | **24 / 24** | – |
| Off-topic questions refused | **85 %** | – |
| Memory record exact match, unseen names | **81.8 %** | – |

<img src="reports/curvas.png" alt="Training and validation loss curves for the three learning-rate experiments" width="820">

Three experiments, one variable (learning rate), chosen by validation loss: **1e-2 → 0.1694** (chosen) · 3e-3 → 0.1722 · 1e-3 → 0.1906. Validation never rises at the end: no overfitting. Full report: [`reports/experimentos.md`](reports/experimentos.md) · error analysis: [`reports/erros.md`](reports/erros.md).

## Data engineering

| Layer | What it holds | Why |
|---|---|---|
| **RAW** (bronze) | CSV / JSONL exactly as downloaded, SHA-256 in the manifest, versioned by DVC | Never edited: any cleaning rule can be fixed and replayed |
| **PROCESSED** (silver) | Types, physical ranges, duplicates, ordering; `qualidade.json` counts what was removed or flagged | Remove the impossible, **flag** the suspicious, never impute |
| **CURATED** (gold) | One training example per JSONL line, chronological 70/15/15 split, `manifest.json` (source, permission, 5 Vs, dataset version) | Ready for the model, fully traceable |

Leakage guards: time-based split · vocabulary built on train only · sensor bucketed with **fixed** physical thresholds (no fitted scaler) · names and real questions reserved for test · model chosen on validation, test opened once.

## MLOps lifecycle

| Tool | Role in Aura |
|---|---|
| **Git + GitHub** | Conventional commits, secrets and personal data kept out by `.gitignore` |
| **DVC** | `dvc.yaml` with two stages (`preparar → experimentos`), `params.yaml`, `dvc.lock` with every input/output hash; `dvc repro` only reruns what changed |
| **MLflow** | One run per experiment: hyper-parameters, dataset version and hash, loss per step, final metrics, curves |
| **Quality gate** | `ia/portao.py` blocks a model unless test loss < 0.5, intent beats the baseline and ≥ 95 % of replies finish |
| **pytest + GitHub Actions** | ~1,370 tests (data rules, split, shapes, masked loss, NumPy = PyTorch parity, API, memory); every push also builds the 3 Docker images and smoke-tests the API |
| **Docker Compose** | `servidor` (real API + healthcheck), `demo` (same API, in-memory database), `treino` + `mlflow` profiles |
| **FastAPI on Vercel** | Loads the versioned weights, validates input (413/422), refuses a model with the wrong format version |

### Case study: a bug fixed and retrained in one morning

On 01 Dec 2026, using Aura on my phone, I noticed that *“tell me today’s routine”* was being treated as a **plan** and Aura offered to save the word “today”. The root cause was in the data: the same sentence had two labels in the training grammar.

| Time | Step |
|---|---|
| 11:15 | Bug found in real use |
| 11:27 | Server guard + grammar fix, with new tests; CI green |
| 12:36 | New data ingested, `dvc repro`, 3 runs in MLflow, quality gate passed, redeployed |

Real-question accuracy went from 18/18 to **24/24** (6 new phrases, none in training) and intent accuracy from 96.7 % to 98.0 %. Not everything improved: memory-record exact match dropped from 88.0 % to 81.8 %, which is why every version is measured as a whole before shipping.

## Quick start

**Google Colab (no install, no credentials):** open
[`notebooks/aura_professor.ipynb`](https://colab.research.google.com/github/WilliamSousaTech/aura-ia/blob/aura-v1.1-professor/notebooks/aura_professor.ipynb)
and run the cells: chat with the real server, run the acceptance battery and, optionally, retrain from scratch on CPU.
What changed in version 1.1 (branch `aura-v1.1-professor`): [`docs/VERSAO_1_1.md`](docs/VERSAO_1_1.md).

**Try the trained model without any credentials** (in-memory database, password `demonstracao`):

```bash
git clone https://github.com/WilliamSousaTech/aura-ia.git && cd aura-ia
docker compose --profile demo up --build demo      # open http://localhost:8001
```

Or ask from the terminal:

```bash
pip install -r requirements.txt
python -m servidor.demo "o que eu faço agora?" "qual a temperatura do quarto?"
```

**Reproduce the training without credentials** (v1.1 default, `preparar.leituras: sinteticas` in `params.yaml`:
simulated sensor readings + the grammar):

```bash
pip install -r requirements-treino.txt
python -m coleta.preparar && python -m ia.experimentos && python -m ia.portao modelo/relatorio.json
```

**Reproduce the training with the real readings** (set `preparar.leituras: raw`; needs the Firebase credentials in `.env`):

```bash
pip install -r requirements-treino.txt
python -m coleta.baixar_firebase     # incremental ingestion → data/raw
dvc repro                            # prepare → 3 experiments → test → reports
python -m ia.portao modelo/relatorio.json
pytest -q
```

Full operations manual (wiring, firmware, Firebase, deployment): [`docs/OPERACAO.md`](docs/OPERACAO.md).

## Repository layout

```text
firmware/     ESP32 sketch: DHT11 + LDR → Firebase, one reading per minute
coleta/       ingestion from Firebase and the RAW → PROCESSED → CURATED pipeline
ia/           tokenizer, grammar, Transformer, training loop, experiments, quality gate
servidor/     FastAPI app, NumPy inference, memory, demo mode
web/          phone-first web app
modelo/       versioned weights, vocabulary and training report
reports/      curves, experiment table, error analysis, MLflow export
tests/        ~1,330 pytest cases
dvc.yaml      pipeline · params.yaml hyper-parameters · dvc.lock hashes of the real run
```

## Sensor dashboard

`GET /painel` shows the last 7 days of the room, aggregated on the server by a pure module ([`servidor/painel.py`](servidor/painel.py)) and drawn in plain SVG. Hours with no reading stay blank instead of being filled in, and the DHT11 error margin is shown on the page. In demo mode the week is synthetic.

<img src="docs/assets/aura-painel.png" alt="Aura dashboard: weekly summary, hourly temperature and humidity charts, a light heatmap by weekday and hour, and a table of routine activities" width="720">

## Limitations and responsible use

One user, one room, 7.7 days of data; training sentences are generated by a grammar I wrote (evaluated with real questions to stay honest); the DHT11 drifts about ±2 °C. Personal data never goes to Git, the live app is password-protected and memory is only saved after explicit confirmation. Not for health or safety decisions. Details in the [model card](docs/MODEL_CARD.md) and [data card](docs/DATA_CARD.md).

## Roadmap

Aura v2 turns the assistant from **reactive** to **proactive**. The sensor-history dashboard is done; next come push reminders, next-hour temperature forecasting and learning the routine from the data itself, plus public MLflow/DVC hosting and production monitoring. See [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Author

**William Sousa** · hardware, data collection, data pipeline, model, training, MLOps and app.
Built as a university capstone (AI + Big Data + MLOps) and developed with the help of an AI coding assistant; the data, training runs and design decisions are mine.

Licensed under the [MIT License](LICENSE).
