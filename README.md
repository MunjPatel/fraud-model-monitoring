# Fraud Model Monitoring & Drift

Fraud model monitoring with PSI drift, delayed outcomes, and alert-style postmortems.

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

## Live demo

[https://mp-fraud-model-monitoring.streamlit.app/](https://mp-fraud-model-monitoring.streamlit.app/)
Committed artifacts under `outputs/` (when present) power the demo dashboard.
