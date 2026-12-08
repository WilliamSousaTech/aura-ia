# Data card · Aura

## Sources

| Source | Kind | Collection | Volume (01 Dec 2026) |
|---|---|---|---|
| ESP32 + DHT11 + LDR | **Real, automatic** | One reading per minute to Firebase `/leituras` | 5,627 readings over 7.7 days |
| Weekly routine (`rotina.yaml`), activity notices, confirmed plans | **Real, declared by the author** | Edited by hand / sent from the phone app | 5 activity notices, confirmed conversations |
| Training sentences | **Synthetic** | Generated from a hand-written grammar (`ia/gramatica.yaml`) | 9,012 train · 600 validation · 606 test examples |

Raw files: ~250 KB in 4 files, tracked by DVC (`data/raw.dvc`), **not** stored in Git.

## Permission and privacy

The data belongs to the author, collected in his own room with his consent, for academic and portfolio use. It reveals a personal routine, so raw data stays out of the repository; only hashes, counts and statistics are published. Credentials live in environment variables. The live app requires a password; a public demo uses an in-memory database with sample values.

## Pipeline

1. **Ingestion** (`coleta/baixar_firebase.py`): authenticated REST, ordered by key (timestamp), starting after the last saved reading, pages of 5,000. Incremental and idempotent.
2. **RAW**: exact copy, never edited, SHA-256 recorded.
3. **PROCESSED** (`coleta/preparar.py`): schema and types, physical ranges (0–60 °C, 0–100 %, LDR 0–4095), duplicates, ordering. Temperature jumps > 5 °C and gaps > 90 s are **flagged, never imputed**. Confirmed conversations whose “what” has no content words are dropped.
4. **CURATED**: one example per JSONL line, chronological 70/15/15 split, `manifest.json`.

## The 5 Vs

| V | In Aura |
|---|---|
| Volume | 5,627 readings, ~250 KB raw, ~10k examples: fits in memory |
| Velocity | One reading per minute, continuous |
| Variety | Numeric series, routine events, free text, structured memory records |
| Veracity | DHT11 error ±2 °C, Wi-Fi gaps, possible wrong confirmations → validation rules |
| Value | Answers grounded in the real routine and the real room |

## Leakage guards

Time-based split · vocabulary from train only · sensor bucketed with fixed physical thresholds (no fitted scaler) · names and real questions reserved for test · synthetic hour-coverage examples only in train · model chosen on validation, test opened once.

## Lineage

`manifest.json` names the dataset version (`aura-quarto-v20261201`) and stores file hashes; every MLflow run logs the dataset name and data hash; `dvc.lock` stores the hash of every pipeline input and output; the commit that adds `modelo/pesos.npz` ties it all to the code.

## Known biases

Single user, single room, hot season (30–39 °C), sensor close to the board heats up, sentences reflect the author’s writing style.
