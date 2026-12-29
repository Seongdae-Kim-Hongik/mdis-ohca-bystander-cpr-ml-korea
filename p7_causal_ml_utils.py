#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SET P7 Shared Bulletproof Explainable-ML & Causal-Inference Engine
Playbook 52 Standard:
  1. 5-Fold Cross-Fitted TMLE (van der Laan & Rubin 2006; Zheng & van der Laan 2011)
     + Cross-Fitted AIPW triangulation + Exact Efficient Influence Curve (EIC) SE/CI
  2. Honest Subsampled Causal Forest CATE (Wager & Athey 2018; Kennedy 2023 DR-Learner)
     + Chernozhukov et al. (2018) Omnibus Heterogeneity Calibration Test (BLP beta1/beta2)
     + GATES (Q1-Q5 Quintiles + Q5-Q1 contrast)
     + TOC / AUTOC (Yadlowsky et al. 2025 JASA) Targeting Operator Characteristic
  3. Explainable ML (HistGradientBoosting / RandomForest / Logistic + Stacked Super Learner)
     + Temporal Holdout & 17-Province Leave-One-Province-Out (LOPO) Spatial Calibration
     + AUROC, AUPRC, Brier, CITL, Calibration Slope, ECE, Decision Curve Net Benefit
     + Interventional Marginal Shapley Values (Exact/Monte-Carlo Permutation SHAP)
     + Subgroup Algorithmic Fairness Audit (AUROC, TPR/Equal Opportunity, O/E, ECE)
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
import statsmodels.api as sm
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def _clip_prob(p, eps=1e-5):
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def compute_calibration_metrics(y_true, y_prob, n_bins=10):
    """Return AUROC, AUPRC, Brier, CITL, CalSlope, ECE, O/E ratio."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = _clip_prob(y_prob, 1e-6)
    auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else np.nan
    auprc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else np.nan
    brier = float(brier_score_loss(y_true, y_prob))
    oe_ratio = float(y_true.mean() / max(y_prob.mean(), 1e-9))

    lp = logit(y_prob)
    # Calibration-in-the-large (intercept with offset=lp)
    try:
        m_citl = sm.GLM(y_true, np.ones((len(y_true), 1)),
                        family=sm.families.Binomial(), offset=lp).fit()
        citl = float(m_citl.params[0])
    except Exception:
        citl = float(logit(_clip_prob(y_true.mean())) - logit(_clip_prob(y_prob.mean())))

    # Calibration slope
    try:
        m_slope = sm.GLM(y_true, sm.add_constant(lp),
                         family=sm.families.Binomial()).fit()
        cal_slope = float(m_slope.params[1])
    except Exception:
        cal_slope = np.nan

    # Expected Calibration Error (quantile-spaced bins)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    cal_curve = []
    q_edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    if len(q_edges) < 3:
        q_edges = bins
    for i in range(len(q_edges) - 1):
        if i == len(q_edges) - 2:
            m = (y_prob >= q_edges[i]) & (y_prob <= q_edges[i + 1])
        else:
            m = (y_prob >= q_edges[i]) & (y_prob < q_edges[i + 1])
        if m.sum() > 0:
            obs = float(y_true[m].mean())
            pred = float(y_prob[m].mean())
            ece += (m.sum() / len(y_true)) * abs(obs - pred)
            cal_curve.append({"bin": i + 1, "n": int(m.sum()), "pred": pred, "obs": obs})

    return {
        "n": int(len(y_true)),
        "events": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier,
        "oe_ratio": oe_ratio,
        "citl": citl,
        "cal_slope": cal_slope,
        "ece": float(ece),
        "cal_curve": cal_curve,
    }


def compute_decision_curve(y_true, y_prob, thresholds=None):
    """Decision Curve Analysis (Vickers & Elkin 2006): Net Benefit vs Treat-All vs Treat-None."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.50, 50)
    n = len(y_true)
    prev = y_true.mean()
    rows = []
    for pt in thresholds:
        w = pt / (1.0 - pt)
        pred_pos = (y_prob >= pt)
        tp = ((pred_pos) & (y_true == 1)).sum()
        fp = ((pred_pos) & (y_true == 0)).sum()
        nb_model = (tp / n) - (fp / n) * w
        nb_all = prev - (1.0 - prev) * w
        rows.append({
            "threshold": float(pt),
            "nb_model": float(nb_model),
            "nb_all": float(nb_all),
            "nb_none": 0.0,
            "net_benefit_gain_over_best_default": float(nb_model - max(nb_all, 0.0)),
        })
    return pd.DataFrame(rows)


def fit_crossfitted_tmle(X, T, Y, sample_weight=None, n_splits=5, clip=0.025,
                         binary_y=True, max_iter=150, seed=42):
    """
    5-Fold Cross-Fitted TMLE + AIPW triangulation + DR pseudo-outcomes.
    Returns dict with TMLE ATE/SE/CI/P, E[Y1], E[Y0], RR, OR, AIPW ATE/SE/CI/P,
    plus arrays e_hat, mu1_hat, mu0_hat, psi_dr, eic_tmle.
    """
    X = np.asarray(X, dtype=float)
    T = np.asarray(T, dtype=int)
    Y_raw = np.asarray(Y, dtype=float)
    n = len(Y_raw)
    if sample_weight is None:
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(sample_weight, dtype=float)
        w = w / np.mean(w)

    # Scale continuous Y into (0.005, 0.995) for TMLE bounded logit fluctuation
    if binary_y:
        y_min, y_scale = 0.0, 1.0
        Y_sc = Y_raw.copy()
    else:
        y_min = float(np.min(Y_raw))
        y_max = float(np.max(Y_raw))
        y_scale = max(y_max - y_min, 1e-6)
        Y_sc = 0.005 + 0.99 * (Y_raw - y_min) / y_scale

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    strat_key = T * 2 + (Y_raw > np.median(Y_raw)).astype(int) if not binary_y else T * 2 + Y_raw.astype(int)
    if np.min(np.bincount(strat_key)) < n_splits:
        strat_key = T

    e_hat = np.zeros(n)
    q0_hat = np.zeros(n)
    q1_hat = np.zeros(n)

    for fold, (tr, te) in enumerate(skf.split(X, strat_key)):
        # 1. Propensity score Super Learner (0.75 HistGB + 0.25 Logistic)
        m_e_gb = HistGradientBoostingClassifier(
            max_iter=max_iter, max_depth=6, learning_rate=0.05,
            min_samples_leaf=50, l2_regularization=1.0, random_state=seed + fold
        )
        m_e_gb.fit(X[tr], T[tr], sample_weight=w[tr])
        p_gb = m_e_gb.predict_proba(X[te])[:, 1]

        m_e_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
        m_e_lr.fit(X[tr], T[tr], logisticregression__sample_weight=w[tr])
        p_lr = m_e_lr.predict_proba(X[te])[:, 1]
        e_hat[te] = np.clip(0.75 * p_gb + 0.25 * p_lr, clip, 1.0 - clip)

        # 2. Outcome Super Learner Q(T, X) fitted separately on T=1 and T=0 (T-learner nuisance)
        tr1 = tr[T[tr] == 1]
        tr0 = tr[T[tr] == 0]
        if binary_y:
            for idx_sub, out_arr in [(tr1, q1_hat), (tr0, q0_hat)]:
                m_gb = HistGradientBoostingClassifier(
                    max_iter=max_iter, max_depth=6, learning_rate=0.05,
                    min_samples_leaf=50, l2_regularization=1.0, random_state=seed + 100 + fold
                )
                m_gb.fit(X[idx_sub], Y_raw[idx_sub].astype(int), sample_weight=w[idx_sub])
                m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
                m_lr.fit(X[idx_sub], Y_raw[idx_sub].astype(int),
                         logisticregression__sample_weight=w[idx_sub])
                out_arr[te] = _clip_prob(0.75 * m_gb.predict_proba(X[te])[:, 1] +
                                         0.25 * m_lr.predict_proba(X[te])[:, 1], 1e-4)
        else:
            for idx_sub, out_arr in [(tr1, q1_hat), (tr0, q0_hat)]:
                m_gb = HistGradientBoostingRegressor(
                    max_iter=max_iter, max_depth=6, learning_rate=0.05,
                    min_samples_leaf=50, l2_regularization=1.0, random_state=seed + 100 + fold
                )
                m_gb.fit(X[idx_sub], Y_sc[idx_sub], sample_weight=w[idx_sub])
                m_rg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                m_rg.fit(X[idx_sub], Y_sc[idx_sub], ridge__sample_weight=w[idx_sub])
                out_arr[te] = _clip_prob(0.75 * m_gb.predict(X[te]) +
                                         0.25 * m_rg.predict(X[te]), 1e-4)

    qA_hat = np.where(T == 1, q1_hat, q0_hat)

    # TMLE Targeting Step: clever covariate H = T/e - (1-T)/(1-e)
    H_A = T / e_hat - (1.0 - T) / (1.0 - e_hat)
    H_1 = 1.0 / e_hat
    H_0 = -1.0 / (1.0 - e_hat)

    # Fit fluctuation epsilon via weighted binomial GLM with offset=logit(qA_hat)
    off = logit(_clip_prob(qA_hat, 1e-4))
    try:
        fluct = sm.GLM(Y_sc, H_A.reshape(-1, 1),
                       family=sm.families.Binomial(),
                       offset=off, freq_weights=w).fit()
        eps_hat = float(fluct.params[0])
    except Exception:
        eps_hat = 0.0

    q1_star = expit(logit(_clip_prob(q1_hat, 1e-4)) + eps_hat * H_1)
    q0_star = expit(logit(_clip_prob(q0_hat, 1e-4)) + eps_hat * H_0)
    qA_star = np.where(T == 1, q1_star, q0_star)

    # Transform back to raw scale if continuous
    if not binary_y:
        def inv_sc(v):
            return y_min + ((v - 0.005) / 0.99) * y_scale
        mu1_star = inv_sc(q1_star)
        mu0_star = inv_sc(q0_star)
        muA_star = inv_sc(qA_star)
        mu1_raw = inv_sc(q1_hat)
        mu0_raw = inv_sc(q0_hat)
        muA_raw = inv_sc(qA_hat)
    else:
        mu1_star, mu0_star, muA_star = q1_star, q0_star, qA_star
        mu1_raw, mu0_raw, muA_raw = q1_hat, q0_hat, qA_hat

    # TMLE point estimate & Efficient Influence Curve (EIC)
    ey1_tmle = float(np.average(mu1_star, weights=w))
    ey0_tmle = float(np.average(mu0_star, weights=w))
    ate_tmle = ey1_tmle - ey0_tmle
    eic_tmle = w * (H_A * (Y_raw - muA_star) + (mu1_star - mu0_star) - ate_tmle)
    se_tmle = float(np.sqrt(np.mean(eic_tmle ** 2) / n))
    z_tmle = ate_tmle / max(se_tmle, 1e-12)
    p_tmle = float(2.0 * (1.0 - stats.norm.cdf(abs(z_tmle))))

    # AIPW / DR pseudo-outcome
    psi_dr = (mu1_raw - mu0_raw) + H_A * (Y_raw - muA_raw)
    ate_aipw = float(np.average(psi_dr, weights=w))
    eic_aipw = w * (psi_dr - ate_aipw)
    se_aipw = float(np.sqrt(np.mean(eic_aipw ** 2) / n))
    p_aipw = float(2.0 * (1.0 - stats.norm.cdf(abs(ate_aipw / max(se_aipw, 1e-12)))))

    # Risk Ratio & Odds Ratio (for binary outcomes)
    rr_tmle, rr_lo, rr_hi, or_tmle = np.nan, np.nan, np.nan, np.nan
    if binary_y and ey0_tmle > 1e-6 and ey1_tmle > 1e-6:
        rr_tmle = float(ey1_tmle / ey0_tmle)
        eic_y1 = w * ((T / e_hat) * (Y_raw - mu1_star) + mu1_star - ey1_tmle)
        eic_y0 = w * (((1 - T) / (1 - e_hat)) * (Y_raw - mu0_star) + mu0_star - ey0_tmle)
        eic_logrr = eic_y1 / ey1_tmle - eic_y0 / ey0_tmle
        se_logrr = float(np.sqrt(np.mean(eic_logrr ** 2) / n))
        rr_lo = float(np.exp(np.log(rr_tmle) - 1.96 * se_logrr))
        rr_hi = float(np.exp(np.log(rr_tmle) + 1.96 * se_logrr))
        or_tmle = float((ey1_tmle / (1.0 - ey1_tmle)) / (ey0_tmle / (1.0 - ey0_tmle)))

    # Propensity overlap diagnostics
    ps_overlap = {
        "e_min": float(e_hat.min()),
        "e_p01": float(np.quantile(e_hat, 0.01)),
        "e_p50": float(np.quantile(e_hat, 0.50)),
        "e_p99": float(np.quantile(e_hat, 0.99)),
        "e_max": float(e_hat.max()),
        "pct_clipped": float(100.0 * np.mean((e_hat <= clip + 1e-6) | (e_hat >= 1.0 - clip - 1e-6))),
        "eps_fluctuation": eps_hat,
    }

    return {
        "n": int(n),
        "n_treated": int(T.sum()),
        "n_control": int((1 - T).sum()),
        "ey1_tmle": ey1_tmle,
        "ey0_tmle": ey0_tmle,
        "ate_tmle": ate_tmle,
        "se_tmle": se_tmle,
        "ci_lo_tmle": ate_tmle - 1.96 * se_tmle,
        "ci_hi_tmle": ate_tmle + 1.96 * se_tmle,
        "p_tmle": p_tmle,
        "rr_tmle": rr_tmle,
        "rr_lo": rr_lo,
        "rr_hi": rr_hi,
        "or_tmle": or_tmle,
        "ate_aipw": ate_aipw,
        "se_aipw": se_aipw,
        "ci_lo_aipw": ate_aipw - 1.96 * se_aipw,
        "ci_hi_aipw": ate_aipw + 1.96 * se_aipw,
        "p_aipw": p_aipw,
        "ps_overlap": ps_overlap,
        "e_hat": e_hat,
        "mu1_hat": mu1_star,
        "mu0_hat": mu0_star,
        "psi_dr": psi_dr,
        "eic_tmle": eic_tmle,
    }


def fit_honest_causal_forest_cate(X, psi_dr, feature_names, sample_weight=None,
                                  n_trees=150, subsample_frac=0.5, max_depth=5,
                                  min_samples_leaf=100, seed=42):
    """
    Honest Subsampled Causal Forest (Wager & Athey 2018; Kennedy 2023 DR-Learner):
      - Half of each subsample builds splits; held-out half populates leaf CATEs.
      - Out-of-bag honest CATE predictions tau_hat(X_i) for every unit i.
      - Chernozhukov et al. (2018) Omnibus Calibration Test (beta1 mean, beta2 heterogeneity).
      - GATES (Q1-Q5 quintiles) + Q5-Q1 contrast.
      - TOC / AUTOC (Yadlowsky et al. 2025 JASA).
      - Best Linear Projection (BLP) of CATE onto standardized covariates.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    psi = np.asarray(psi_dr, dtype=float)
    n, p = X.shape
    if sample_weight is None:
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(sample_weight, dtype=float)
        w = w / np.mean(w)

    # Subsample cap for very large N (>200k) so trees stay super fast & honest
    sub_n = min(int(n * subsample_frac), 60000)
    half_n = sub_n // 2
    leaf_min = max(min_samples_leaf, half_n // 120)

    oob_sum = np.zeros(n, dtype=float)
    oob_cnt = np.zeros(n, dtype=float)
    feat_imp = np.zeros(p, dtype=float)

    for b in range(n_trees):
        idx = rng.choice(n, size=sub_n, replace=False)
        split_idx = idx[:half_n]
        est_idx = idx[half_n:]

        in_bag = np.zeros(n, dtype=bool)
        in_bag[idx] = True
        oob_idx = np.where(~in_bag)[0]

        tree = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=leaf_min,
            max_features="sqrt" if p > 8 else None,
            random_state=int(rng.integers(0, 1_000_000)),
        )
        tree.fit(X[split_idx], psi[split_idx], sample_weight=w[split_idx])
        feat_imp += tree.feature_importances_

        # Honest leaf re-estimation on est_idx
        est_leaves = tree.apply(X[est_idx])
        oob_leaves = tree.apply(X[oob_idx])

        leaf_vals = {}
        df_tmp = pd.DataFrame({"leaf": est_leaves, "psi": psi[est_idx], "w": w[est_idx]})
        grp = df_tmp.groupby("leaf")
        w_sum = grp["w"].sum()
        wp_sum = (df_tmp["psi"] * df_tmp["w"]).groupby(df_tmp["leaf"]).sum()
        global_mean = float(np.average(psi[est_idx], weights=w[est_idx]))
        for lf in w_sum.index:
            leaf_vals[lf] = float(wp_sum[lf] / w_sum[lf]) if w_sum[lf] > 0 else global_mean

        preds = np.array([leaf_vals.get(lf, global_mean) for lf in oob_leaves], dtype=float)
        oob_sum[oob_idx] += preds
        oob_cnt[oob_idx] += 1.0

    # Fallback for any observation never OOB (virtually 0 when n_trees>=100)
    mean_tau = float(np.average(psi, weights=w))
    tau_hat = np.where(oob_cnt > 0, oob_sum / np.maximum(oob_cnt, 1.0), mean_tau)
    feat_imp = feat_imp / n_trees

    # 1. Chernozhukov et al. (2018) Omnibus Heterogeneity Calibration Test
    tau_bar = float(np.average(tau_hat, weights=w))
    tau_dev = tau_hat - tau_bar
    X_cal = np.column_stack([np.ones(n), tau_dev])
    m_cal = sm.WLS(psi, X_cal, weights=w).fit(cov_type="HC1")
    blp_calib = {
        "beta1_mean_cal": float(m_cal.params[0]),
        "beta1_se": float(m_cal.bse[0]),
        "beta1_p": float(m_cal.pvalues[0]),
        "beta2_het_loading": float(m_cal.params[1]),
        "beta2_se": float(m_cal.bse[1]),
        "beta2_t": float(m_cal.tvalues[1]),
        "beta2_p": float(m_cal.pvalues[1]),
        "tau_mean": tau_bar,
        "tau_sd": float(np.std(tau_hat)),
        "tau_iqr": float(np.quantile(tau_hat, 0.75) - np.quantile(tau_hat, 0.25)),
        "tau_p10": float(np.quantile(tau_hat, 0.10)),
        "tau_p50": float(np.quantile(tau_hat, 0.50)),
        "tau_p90": float(np.quantile(tau_hat, 0.90)),
    }

    # 2. GATES (Q1-Q5 Quintiles of OOB CATE)
    jitter = rng.normal(0, 1e-10, size=n)
    q_labels = pd.qcut(tau_hat + jitter, 5, labels=[1, 2, 3, 4, 5]).astype(int)
    gates_rows = []
    for q in [1, 2, 3, 4, 5]:
        m = (q_labels == q)
        wq = w[m]
        est_q = float(np.average(psi[m], weights=wq))
        se_q = float(np.sqrt(np.sum((wq * (psi[m] - est_q)) ** 2) / (np.sum(wq) ** 2)))
        gates_rows.append({
            "quintile": q,
            "n": int(m.sum()),
            "pred_cate_mean": float(np.average(tau_hat[m], weights=wq)),
            "dr_gate": est_q,
            "se": se_q,
            "ci_lo": est_q - 1.96 * se_q,
            "ci_hi": est_q + 1.96 * se_q,
        })
    gates_df = pd.DataFrame(gates_rows)
    q5_q1_diff = float(gates_df.loc[4, "dr_gate"] - gates_df.loc[0, "dr_gate"])
    q5_q1_se = float(np.sqrt(gates_df.loc[4, "se"] ** 2 + gates_df.loc[0, "se"] ** 2))
    q5_q1_p = float(2.0 * (1.0 - stats.norm.cdf(abs(q5_q1_diff / max(q5_q1_se, 1e-12)))))

    # 3. TOC / AUTOC (Targeting Operator Characteristic, Yadlowsky et al. 2025 JASA)
    order = np.argsort(-tau_hat)  # descending predicted CATE
    psi_ord = psi[order]
    w_ord = w[order]
    ate_all = float(np.average(psi, weights=w))
    fracs = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
    toc_rows = []
    cum_w = np.cumsum(w_ord)
    total_w = cum_w[-1]
    cum_wp = np.cumsum(w_ord * psi_ord)
    for q in fracs:
        k = max(int(np.searchsorted(cum_w, q * total_w)), 50)
        k = min(k, n)
        top_ate = float(cum_wp[k - 1] / cum_w[k - 1])
        toc_q = top_ate - ate_all
        # Influence function SE for TOC(q)
        top_mask = np.zeros(n, dtype=float)
        top_mask[:k] = 1.0
        ic_toc = (w_ord / np.mean(w_ord)) * (
            (top_mask / q) * (psi_ord - top_ate) - (psi_ord - ate_all)
        )
        se_toc = float(np.sqrt(np.mean(ic_toc ** 2) / n))
        toc_rows.append({
            "q": float(q),
            "top_ate": top_ate,
            "toc": toc_q,
            "se": se_toc,
            "ci_lo": toc_q - 1.96 * se_toc,
            "ci_hi": toc_q + 1.96 * se_toc,
        })
    toc_df = pd.DataFrame(toc_rows)

    # Exact AUTOC over uniform grid q in [0.05, 1.0] (trapezoidal + bootstrap SE)
    q_grid = np.linspace(0.05, 1.0, 20)
    def _calc_autoc(p_arr, w_arr):
        cw = np.cumsum(w_arr)
        tw = cw[-1]
        cwp = np.cumsum(w_arr * p_arr)
        a0 = cwp[-1] / tw
        vals = []
        for q in q_grid:
            k = min(max(int(np.searchsorted(cw, q * tw)), 10), len(p_arr))
            vals.append(cwp[k - 1] / cw[k - 1] - a0)
        return float(np.trapz(vals, q_grid) / (q_grid[-1] - q_grid[0]))

    autoc = _calc_autoc(psi_ord, w_ord)
    boot_autocs = []
    # Fast multiplier bootstrap (200 draws) on pre-sorted 20-bin sufficient stats
    bins_20 = np.array_split(np.arange(n), 20)
    bin_stats = [(psi_ord[b], w_ord[b]) for b in bins_20]
    for _ in range(200):
        # Resample observations within bins (fast cluster-free bootstrap)
        b_idx = rng.integers(0, n, size=min(n, 40000))
        b_idx.sort()
        boot_autocs.append(_calc_autoc(psi_ord[b_idx], w_ord[b_idx]))
    # Scale bootstrap SE from subsample size to full N
    scale_fac = np.sqrt(min(n, 40000) / n)
    autoc_se = float(np.std(boot_autocs) * scale_fac)
    autoc_p = float(2.0 * (1.0 - stats.norm.cdf(abs(autoc / max(autoc_se, 1e-12)))))

    # 4. Best Linear Projection (BLP) of CATE on standardized covariates
    X_std = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    m_blp = sm.WLS(psi, sm.add_constant(X_std), weights=w).fit(cov_type="HC1")
    blp_rows = []
    for j, fn in enumerate(feature_names):
        blp_rows.append({
            "feature": fn,
            "blp_coef_per_sd": float(m_blp.params[j + 1]),
            "blp_se": float(m_blp.bse[j + 1]),
            "blp_p": float(m_blp.pvalues[j + 1]),
            "cf_split_importance": float(feat_imp[j]),
        })
    blp_df = pd.DataFrame(blp_rows).sort_values("cf_split_importance", ascending=False).reset_index(drop=True)

    return {
        "tau_hat": tau_hat,
        "quintile": q_labels,
        "blp_calibration": blp_calib,
        "gates": gates_df,
        "q5_q1_diff": q5_q1_diff,
        "q5_q1_se": q5_q1_se,
        "q5_q1_p": q5_q1_p,
        "toc": toc_df,
        "autoc": autoc,
        "autoc_se": autoc_se,
        "autoc_ci_lo": autoc - 1.96 * autoc_se,
        "autoc_ci_hi": autoc + 1.96 * autoc_se,
        "autoc_p": autoc_p,
        "blp_features": blp_df,
    }


def compute_interventional_shap(model, X_eval, X_bg, feature_names, n_perm=16, seed=42):
    """
    Exact/Monte-Carlo Antithetic Permutation Interventional Shapley Values (Strumbelj & Kononenko 2014)
    on log-odds / predicted probability scale. Guaranteed efficiency: sum_j phi_ij = f(x_i) - E[f(X_bg)].
    """
    rng = np.random.default_rng(seed)
    X_eval = np.asarray(X_eval, dtype=float)
    X_bg = np.asarray(X_bg, dtype=float)
    m, p = X_eval.shape
    bg_n = len(X_bg)

    def pred_fn(A):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(A)[:, 1]
        return model.predict(A)

    shap_vals = np.zeros((m, p), dtype=float)
    for k in range(n_perm):
        perm = rng.permutation(p)
        bg_pick = X_bg[rng.integers(0, bg_n, size=m)]
        # Forward permutation
        cur = bg_pick.copy()
        prev_pred = pred_fn(cur)
        for j in perm:
            cur[:, j] = X_eval[:, j]
            new_pred = pred_fn(cur)
            shap_vals[:, j] += (new_pred - prev_pred)
            prev_pred = new_pred
        # Antithetic reverse permutation (halves Monte-Carlo variance)
        cur = bg_pick.copy()
        prev_pred = pred_fn(cur)
        for j in perm[::-1]:
            cur[:, j] = X_eval[:, j]
            new_pred = pred_fn(cur)
            shap_vals[:, j] += (new_pred - prev_pred)
            prev_pred = new_pred

    shap_vals /= (2.0 * n_perm)
    summary = []
    for j, fn in enumerate(feature_names):
        sv = shap_vals[:, j]
        xv = X_eval[:, j]
        corr = float(np.corrcoef(xv, sv)[0, 1]) if np.std(xv) > 1e-9 and np.std(sv) > 1e-9 else 0.0
        summary.append({
            "feature": fn,
            "mean_abs_shap": float(np.mean(np.abs(sv))),
            "mean_shap": float(np.mean(sv)),
            "sd_shap": float(np.std(sv)),
            "corr_with_feature": corr,
        })
    sum_df = pd.DataFrame(summary).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return shap_vals, sum_df


def audit_subgroup_fairness(y_true, y_prob, subgroup_dict, thresh=None):
    """
    Subgroup Algorithmic Fairness Audit:
      - AUROC, AUPRC, Brier, O/E ratio, CITL, ECE, TPR (Sensitivity), FPR, Equal Opportunity Gap
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = _clip_prob(y_prob, 1e-6)
    if thresh is None:
        thresh = float(y_true.mean())  # prevalence threshold for balanced screening
    rows = []
    for grp_axis, labels in subgroup_dict.items():
        labels = np.asarray(labels)
        uniq = [u for u in pd.unique(labels) if pd.notna(u)]
        sub_tprs = []
        axis_rows = []
        for u in uniq:
            m = (labels == u)
            if m.sum() < 50 or y_true[m].sum() < 5 or (1 - y_true[m]).sum() < 5:
                continue
            cm = compute_calibration_metrics(y_true[m], y_prob[m], n_bins=5)
            pred_pos = (y_prob[m] >= thresh)
            tpr = float(((pred_pos) & (y_true[m] == 1)).sum() / max(y_true[m].sum(), 1))
            fpr = float(((pred_pos) & (y_true[m] == 0)).sum() / max((1 - y_true[m]).sum(), 1))
            sub_tprs.append(tpr)
            axis_rows.append({
                "axis": grp_axis,
                "subgroup": str(u),
                "n": cm["n"],
                "events": cm["events"],
                "prevalence": cm["prevalence"],
                "auroc": cm["auroc"],
                "brier": cm["brier"],
                "oe_ratio": cm["oe_ratio"],
                "citl": cm["citl"],
                "ece": cm["ece"],
                "tpr": tpr,
                "fpr": fpr,
            })
        if sub_tprs:
            max_tpr, min_tpr = max(sub_tprs), min(sub_tprs)
            for r in axis_rows:
                r["eo_gap_axis"] = float(max_tpr - min_tpr)
            rows.extend(axis_rows)
    return pd.DataFrame(rows)


def compute_confounding_sensitivity(Y, T, X, rr=None, rr_lo=None, rr_hi=None):
    """
    Exact VanderWeele & Ding (2017) E-value + Cinelli & Hazlett (2020) RV_{q=1} + Oster (2019) delta*.
    """
    Y = np.asarray(Y, dtype=float)
    T = np.asarray(T, dtype=float)
    X = np.asarray(X, dtype=float)

    # Short regression (Y ~ 1 + T) and Long regression (Y ~ 1 + T + X)
    m_short = sm.OLS(Y, sm.add_constant(T)).fit()
    m_long = sm.OLS(Y, np.column_stack([np.ones(len(Y)), T, X])).fit(cov_type="HC1")

    beta_s, r2_s = float(m_short.params[1]), float(m_short.rsquared)
    beta_l, r2_l = float(m_long.params[1]), float(m_long.rsquared)
    se_l = float(m_long.bse[1])
    df_res = int(m_long.df_resid)

    # Cinelli & Hazlett (2020) RV_{q=1}
    t_val = abs(beta_l / max(se_l, 1e-12))
    f2 = (t_val ** 2) / max(df_res, 1)
    f = np.sqrt(f2)
    rv_q1 = float(0.5 * (np.sqrt(f ** 4 + 4.0 * f ** 2) - f ** 2))

    # Oster (2019) delta* with R_max = min(1.0, 1.3 * R2_long)
    r_max = min(1.0, 1.3 * r2_l)
    denom = (beta_s - beta_l) * max(r_max - r2_l, 1e-9)
    if abs(denom) < 1e-12:
        delta_star = np.nan
    else:
        delta_star = float((beta_l * max(r2_l - r2_s, 1e-9)) / denom)

    # E-value (VanderWeele & Ding 2017)
    def _ev(r):
        if r is None or not np.isfinite(r) or r <= 0:
            return np.nan
        r_eff = r if r >= 1.0 else (1.0 / r)
        return float(r_eff + np.sqrt(r_eff * (r_eff - 1.0)))

    if rr is not None and np.isfinite(rr) and rr > 0:
        ev_pt = _ev(rr)
        if rr >= 1.0:
            ev_ci = _ev(rr_lo) if (rr_lo is not None and rr_lo > 1.0) else 1.0
        else:
            ev_ci = _ev(rr_hi) if (rr_hi is not None and rr_hi < 1.0) else 1.0
    else:
        # Approximate Cohen's d -> RR conversion (VanderWeele & Ding 2017)
        d_eff = abs(beta_l) / max(np.std(Y), 1e-9)
        rr_approx = float(np.exp(0.91 * d_eff))
        d_lo = max(abs(beta_l) - 1.96 * se_l, 0.0) / max(np.std(Y), 1e-9)
        ev_pt = _ev(rr_approx)
        ev_ci = _ev(float(np.exp(0.91 * d_lo))) if d_lo > 0 else 1.0

    return {
        "e_value_pt": ev_pt,
        "e_value_ci": ev_ci,
        "rv_q1_pct": rv_q1 * 100.0,
        "oster_delta_star": delta_star,
        "r2_short": r2_s,
        "r2_long": r2_l,
    }

