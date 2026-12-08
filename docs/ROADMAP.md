# Roadmap · Aura v2

Aura v1 is **reactive**: it answers when asked, and the routine is typed in by hand. Aura v2 makes it **proactive** and lets it **learn from the data**, while keeping the same core: a routine assistant grounded in the real room.

## Product features

| # | Feature | What it does | What it shows | Status |
|---|---|---|---|---|
| 1 | **Sensor and routine dashboard** | Room history, hours per activity per week, how much of the planned routine was followed | Big Data made visible: a week of readings aggregated server-side, SVG charts | **Done** · `/painel` ([`servidor/painel.py`](../servidor/painel.py)); a Parquet + DuckDB store for longer history is still planned |
| 2 | **Proactive reminders** | Push notifications: upcoming plans, “the room is above 33 °C, open the window”, a 7 am daily summary | Events, scheduling, a real product loop | Planned |
| 3 | **Next-hour temperature forecast** | Predicts the room temperature one hour ahead and uses it in replies | A second ML problem (time series) with its own baseline and evaluation | Planned |
| 4 | **Learning the routine** | Detects the likely activity from sensor and notice patterns and proposes routine changes for confirmation | Activity recognition from IoT data, human-in-the-loop | Planned |
| 5 | **Multiple users** | Separate profiles, routines and sensors | Per-user data, privacy and a model that generalises | Planned |

Suggested order: 1 (done) and 2 (fast, visual) → 3 → 4 → 5.

## Engineering and MLOps

| Area | Upgrade | Status |
|---|---|---|
| Showcase | English README with demo GIF, architecture diagram, model card, data card | **Done** |
| Showcase | Public demo with the trained model and sample data (`AURA_MODO=demo`) | Ready to deploy |
| Code quality | `src/` package with `pyproject.toml` (uv), ruff, mypy, pre-commit, Makefile, coverage badge | Planned |
| Experiment tracking | Public MLflow and DVC remote hosted on DagsHub | Planned |
| Model registry | MLflow registry with staging/production, promoted by the quality gate | Planned |
| Continuous training | Scheduled retraining in GitHub Actions: ingest → train → gate → deploy, metrics posted on the pull request | Planned |
| Data contracts | Validation rules declared with pandera | Planned |
| Monitoring | `/metrics` for Prometheus, Grafana dashboard (latency, errors, confidence, `<unk>` rate) and Evidently drift reports | Planned |
| Orchestration | Prefect flows for ingestion and training | Planned |
| IoT | ESP32 publishing via MQTT (Mosquitto in Docker) | Planned |
| ML | Classic baseline (TF-IDF + logistic regression), ONNX export, latency benchmark | Planned |

## Already delivered in v1

ESP32 data collection · incremental ingestion · layered pipeline with quality rules · chronological split with leakage guards · Transformer trained from scratch · DVC pipeline · MLflow tracking · quality gate · ~1,330 tests · GitHub Actions CI · Docker Compose · FastAPI on Vercel · a same-day fix-and-retrain cycle in real use.
