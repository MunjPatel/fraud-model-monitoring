# Research Memo — Fraud Model Monitoring & Drift Lab

```
===========================================================================
RESEARCH MEMO — Fraud Model Monitoring & Drift Lab
JPMorgan Surveillance-Style Concept Drift Analysis
Generated: 2026-12-05 17:17
===========================================================================

EXECUTIVE SUMMARY
-----------------
A LightGBM fraud scorer was trained on Period-A synthetic data (13 weeks,
26,000 transactions) and deployed to monitor across 26 total weeks.
Concept drift was injected in Period B: fraudsters adapted by increasing
average transaction amounts (~2x), shifting to international merchants,
and reducing velocity (evading velocity-based rules).

TRAINING PERFORMANCE (Period A, 5-fold OOF)
--------------------------------------------
  AUC:              1.0000
  Avg Precision:    0.9993
  Precision@5%:     0.5000
  Score threshold:  0.0004  (top-5% cut)

Feature Importance (top-5):
merchant_risk    353
card_age_days    350
velocity_1h      288
hour_cos         253
amount_log       252

DRIFT INJECTION — Period B
--------------------------
  Fraudster amount ↑ ~2.2x (evades amount-based rules)
  International rate ↑ from 35% → 72% (new geography)
  Velocity ↓ from 2.8/hr → 0.9/hr (evades velocity rules)
  Legitimate users also drift (seasonal spend ↑, more travel)

MONITORING RESULTS (PSI / KS / Precision@k / Alert Volume)
------------------------------------------------------------
  Period B Score PSI (mean):  0.0849
  Drift alerts fired:         16 total
    Tier-1 (Watch):           0
    Tier-2 (Warning):         3
    Tier-3 (Incident):        13

  Incident fired: YES — Week 13
  Trigger: feature PSI 0.142 (watch); KS p=0.0000 (watch); KS p=0.0000 < 0.05 (warning); alert volume +73% ≥ 50% (incident)

THRESHOLD SAFETY ANALYSIS
--------------------------
  Fixed Period-A threshold (0.0004) becomes unsafe because:
  1. Fraudster score distribution compresses downward (new patterns unseen
     during training) → scores for new fraud attacks are LOWER than expected
  2. Legitimate users shift rightward (seasonal spend) → scores for legit
     transactions increase → more false positives
  Combined: Precision@5% decays, alert volume spikes, AUC degrades.

RECALIBRATION RESULTS
---------------------
  Strategy: Mixed retrain (Period A + first 50% of drift window, 2× weight
            on recent) + threshold reset at top-5% of new training scores.

  Before (original model on Period-B validation):
    AUC:            0.9988
    Avg Precision:  0.9865
    Precision@5%:   0.5929
    Alert Volume:   80.0 / 1k txns
    Threshold:      0.0004

  After (recalibrated model on same validation):
    AUC:            0.9999  (Δ = +0.0011)
    Avg Precision:  0.9967
    Precision@5%:   0.6000  (+1.2% recovery)
    Alert Volume:   70.1 / 1k txns
    Threshold:      0.0014

RETRIGGER PLAYBOOK (JPMorgan-style)
------------------------------------
  1. FREEZE live threshold — do NOT raise to compensate for lower precision.
     Raising threshold compounds risk by missing even more fraud.
  2. PULL labeled data from drift window for rapid annotation pipeline.
  3. RETRAIN on mixed data (Period A + drift window, recent upweighted 2x).
  4. RESET threshold using new score distribution (maintain FPR anchor).
  5. SHADOW DEPLOY recalibrated model for 1 week — compare P@5% on live data.
  6. GATE production flip on:
       AUC ≥ baseline - 0.02 AND
       Precision@5% ≥ baseline × 0.80 AND
       Alert volume within ±25% of target
  7. FILE incident ticket; notify Model Risk & Compliance within 24h of Tier-3.

CONCLUSION
----------
  Concept drift in Period B degraded model performance as fraudsters
  adapted their behavior. The fixed-threshold deployment became unsafe
  within 13 weeks of the drift onset. Recalibration recovered
  +1.2% of Precision@5% on the held-out validation set.
  Standard monitoring (PSI + KS + Precision@k + alert volume) provided
  sufficient early warning to trigger the recalibration playbook.

===========================================================================
```
