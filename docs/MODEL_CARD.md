# Model card · Aura

> **Version 1.1 (13 Dec 2026, branch `aura-v1.1-professor`).** Same architecture, retrained with a larger grammar
> (day plans asked in many ways, more off-topic families) and **simulated** sensor readings instead of the private
> ESP32 CSVs. 297,408 parameters, vocabulary 1,095, 3,000 steps, chosen run lr 3e-3. Test set: loss 0.1689,
> intent 99.3 % (keywords 34.7 %), memory record exact 90.2 %, unseen off-topic refused 95 %, real phone questions
> 23/24. Acceptance battery through the real server: see [`VERSAO_1_1.md`](VERSAO_1_1.md). The card below
> describes the 01 Dec 2026 model (commit `3d50574`).

## Summary

| | |
|---|---|
| **Task** | Given a short Portuguese message and the current context (day, hour, activity notice, sensor state and room temperature/humidity/light buckets), generate the intent, the suitable activity, an optional memory record and a reply. |
| **Type** | Decoder-only Transformer language model (GPT-style), trained from random weights. No pretrained model, no external LLM API. |
| **Size** | 277,824 parameters · 3 blocks · 4 attention heads · embedding 64 · MLP 64→256→64 (GELU) · vocabulary 942 · context 112 tokens |
| **Framework** | PyTorch for training; NumPy for inference (same weights, parity covered by tests) |
| **Version** | Format v3 · trained 01 Dec 2026 · dataset `aura-quarto-v20261201` · MLflow run `12d8e587` (lr 1e-2) · commit `3d50574` |
| **Author** | William Sousa |

## Intended use

- A personal, single-user routine assistant: “what should I do now?”, “what do I have tomorrow?”, saving plans such as “calculus exam tomorrow morning”, and comments on the room environment.
- A teaching and portfolio project showing a full data + ML + MLOps cycle on real IoT data.

**Out of scope:** general knowledge (off-topic questions are refused), health, safety or any high-stakes decision, other users’ routines without retraining.

## Training

| | |
|---|---|
| Objective | Next-token prediction with **masked cross-entropy**: only the generated part (intent, activity, record, reply) counts; context and message are inputs |
| Optimiser | AdamW (β 0.9/0.99, weight decay 0.01), linear warm-up then cosine decay, gradient clipping at 1.0 |
| Schedule | 2,000 steps, batch 64, evaluation every 200 steps, best checkpoint by validation loss, early stopping after 6 evaluations without improvement |
| Hardware | Laptop CPU, ~14 minutes per run |
| Selection | 3 runs varying only the learning rate (1e-2, 3e-3, 1e-3); chosen by validation loss; test set opened once for the chosen run |
| Regularisation | Dropout 0.1; 35 % of names replaced by `<unk>` so the model learns to **copy** names via pointer tokens instead of memorising them |

## Evaluation

Chronological held-out test set (606 examples), opened once:

| Metric | Value | Reference |
|---|---:|---:|
| Test loss | 0.1739 | uniform guess 6.848 |
| Perplexity | 1.19 | – |
| Intent accuracy (free generation, 150 examples) | 98.0 % | keywords 36.8 %, majority 17.0 % |
| Intent accuracy (teacher-forced) | 99.3 % | – |
| Activity accuracy | 100 % | routine lookup 36.0 % |
| Replies that end by themselves (`<eos>`) | 100 % | – |
| Distinct replies | 78.7 % | – |
| Memory record exact match (unseen names) | 81.8 % | – |
| Real questions from phone screenshots (not in training) | 24 / 24 | – |
| Off-topic questions refused | 85 % | – |

**Quality gate** (`ia/portao.py`): test loss < 0.5, intent above the keyword baseline and ≥ 95 % of replies finishing. This model: **passed**.

## Known limitations

- Trained on one person’s routine in one room over 7.7 days, in a hot season; it does not generalise to other people or seasons without new data.
- Training sentences come from a hand-written grammar (the context is real). Real phone questions are used for evaluation to keep this honest.
- Activity accuracy is partly circular: the label comes from the registered routine and notices. The gate does not use it.
- 15 % of off-topic questions are not refused; similar intents (`agenda` vs `semana`) can be confused.
- Memory-record exact match dropped from 88.0 % (28 Nov) to 81.8 % (01 Dec) after the grammar changed.

## Safety measures in the product

- Numbers in replies (temperature, humidity) are filled by the server from the real sensor, never generated.
- Plans are only saved after the user taps **Confirm**; a server guard rejects records whose “what” has no content words.
- Every reply shows its origin (model, routine lookup or fallback rules) and confidence, plus a “student prototype” notice.
