# Bystander CPR heterogeneity and ML calibration in out-of-hospital cardiac arrest, Korea 2008-2024

Analysis code only. The microdata (Korea Disease Control and Prevention Agency Out-of-Hospital Cardiac Arrest Surveillance) are available on application through the Statistics Korea MicroData Integrated Service (https://mdis.kostat.go.kr) and are not redistributed here.

- `run_p7_01_ohca_causal_ml.py` - cohort construction, TMLE/AIPW, causal forest, temporal and leave-one-province-out validation, SHAP, fairness audit
- `make_p7_01_figures.py` - figures
- `p7_causal_ml_utils.py`, `causal_bulletproof_utils.py` - estimator functions

Set `OHCA_PARQUET` to the path of the merged 2008-2024 parquet file. Requires Python 3 with numpy, pandas, pyarrow, scipy, statsmodels, scikit-learn and matplotlib.
