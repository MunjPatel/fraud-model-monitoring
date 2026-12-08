# Fraud Model Monitoring & Drift

Fraud model monitoring with PSI drift, delayed outcomes, and alert-style postmortems.

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

Committed artifacts under `outputs/` (when present) power the demo dashboard.
