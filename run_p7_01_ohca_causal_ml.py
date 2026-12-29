#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P7-1: Heterogeneous Survival & Neurological Benefits of Bystander CPR and Explainable ML
Spatial-Fairness Calibration Across 17 Years of Out-of-Hospital Cardiac Arrest in Korea (2008-2024)
Target Journal: Academic Emergency Medicine (Wiley · SCIE Q1 · $0 APC · Double-Blind)
Author: Seongdae Kim, PhD (Sole Author)
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HIST_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIST_ROOT)
import p7_causal_ml_utils as p7
import causal_bulletproof_utils as cbu

BASE = HIST_ROOT
RES_DIR = os.path.join(BASE, "02_results")
os.makedirs(RES_DIR, exist_ok=True)

PARQUET_PATH = os.environ.get("OHCA_PARQUET", "ohca_2008_2024.parquet")  # MDIS microdata, not redistributed

SIDO_EN = {
    "서울": "Seoul", "부산": "Busan", "대구": "Daegu", "인천": "Incheon",
    "광주": "Gwangju", "대전": "Daejeon", "울산": "Ulsan", "세종": "Sejong",
    "경기": "Gyeonggi", "강원": "Gangwon", "충북": "Chungbuk", "충남": "Chungnam",
    "전북": "Jeonbuk", "전남": "Jeonnam", "경북": "Gyeongbuk", "경남": "Gyeongnam",
    "제주": "Jeju"
}
METRO_SET = {"Seoul", "Busan", "Daegu", "Incheon", "Gwangju", "Daejeon", "Ulsan", "Sejong"}


def load_and_harmonize():
    pf = pq.ParquetFile(PARQUET_PATH)
    df = pd.concat([pf.read_row_group(i).to_pandas() for i in range(pf.num_row_groups)], ignore_index=True)
    raw_n = len(df)

    def coal(cols):
        s = df[cols[0]].copy()
        for c in cols[1:]:
            s = s.combine_first(df[c])
        return s

    d = pd.DataFrame({
        "year": df["연도"].astype(int),
        "sex_code": coal(["성별코드", "성별"]),
        "age": pd.to_numeric(coal(["만연령", "연령(만_나이)"]), errors="coerce"),
        "witness": coal(["병원도착전급성심장정지목격여부코드", "병원_도착_전_급성심장정지_목격_여부"]),
        "wtype": coal(["급성심장정지환자발견자또는목격자유형코드", "급성심장정지_환자의_발견자_또는_목격자_유형"]),
        "bcpr_raw": coal(["일반인심폐소생술시행여부코드", "일반인_심폐소생술_시행여부"]),
        "loc": coal(["급성심장정지발생장소코드", "급성심장정지_발생_장소"]),
        "loc_priv": coal(["급성심장정지발생장소_비공공장소코드", "급성심장정지_발생_장소(비공공장소_세부)"]),
        "act": coal(["급성심장정지발생당시활동코드", "급성심장정지_발생_당시_활동"]),
        "cause": coal(["급성심장정지발생원인코드", "급성심장정지_발생_원인"]),
        "cause_dis": coal(["급성심장정지발생원인_질병코드", "급성심장정지_발생_원인(질병_세부)"]),
        "pre_rosc_raw": coal(["병원도착전자발순환회복여부코드", "병원_도착_전_자발순환_회복_여부"]),
        "cpc1": coal(["생존퇴원시신경학적결과코드", "생존퇴원_시_신경학적_결과", "생존퇴원_시_신경학적결과"]),
        "cpc2": coal(["2차이송병원생존퇴원시신경학적결과코드", "2차_이송병원_생존퇴원_시_신경학적_결과"]),
        "sido_kr": coal(["환자발생장소시도코드", "환자_발생장소_시도"]),
    })

    # Clean invalid age sentinel (>110) and missing sex/sido
    n_bad_age = int((d["age"].isna() | (d["age"] < 0) | (d["age"] > 110)).sum())
    d = d[(d["age"] >= 0) & (d["age"] <= 110) & d["sex_code"].isin([1.0, 2.0])].copy()
    d["province"] = d["sido_kr"].map(SIDO_EN)
    d = d[d["province"].notna()].copy()

    # Outcomes (100% harmonized across 2008-2024)
    d["cpc_final"] = d["cpc2"].combine_first(d["cpc1"])
    d["good_cpc"] = d["cpc_final"].isin([1.0, 2.0]).astype(int)
    d["surv_dc"] = d["cpc_final"].isin([1.0, 2.0, 3.0, 4.0]).astype(int)
    d["pre_rosc"] = np.where(d["pre_rosc_raw"] == 1.0, 1.0,
                    np.where(d["pre_rosc_raw"] == 2.0, 0.0, np.nan))

    # Duty responder / EMS-witnessed exclusion (wtype==1 or bcpr_raw==8)
    d["is_duty_witnessed"] = ((d["wtype"] == 1.0) | (d["bcpr_raw"] == 8.0)).astype(int)
    n_duty = int(d["is_duty_witnessed"].sum())
    lay = d[d["is_duty_witnessed"] == 0].copy().reset_index(drop=True)

    # Exposure & harmonized clinical covariates
    lay["bcpr"] = (lay["bcpr_raw"] == 2.0).astype(int)
    lay["bcpr_doc"] = np.where(lay["bcpr_raw"] == 2.0, 1.0,
                      np.where(lay["bcpr_raw"] == 1.0, 0.0, np.nan))
    lay["male"] = (lay["sex_code"] == 1.0).astype(int)
    lay["witnessed"] = (lay["witness"] == 2.0).astype(int)
    lay["witness_unk"] = (lay["witness"] == 9.0).astype(int)
    lay["loc_public"] = (lay["loc"] == 1.0).astype(int)
    lay["loc_home"] = ((lay["loc"] == 2.0) & (lay["loc_priv"] == 1.0)).astype(int)
    lay["loc_other_nonpub"] = ((lay["loc"] == 2.0) & (lay["loc_priv"] != 1.0)).astype(int)
    lay["loc_unk"] = lay["loc"].isin([8.0, 9.0]).astype(int)
    lay["cause_cardiac"] = ((lay["cause"] == 1.0) & (lay["cause_dis"] == 1.0)).astype(int)
    lay["cause_oth_med"] = ((lay["cause"] == 1.0) & (lay["cause_dis"] != 1.0)).astype(int)
    lay["cause_trauma"] = (lay["cause"] == 2.0).astype(int)
    lay["act_daily"] = (lay["act"] == 7.0).astype(int)
    lay["act_active"] = lay["act"].isin([2.0, 3.0, 4.0, 6.0]).astype(int)
    lay["metro"] = lay["province"].isin(METRO_SET).astype(int)
    lay["seoul_cap"] = lay["province"].isin({"Seoul", "Incheon", "Gyeonggi"}).astype(int)
    lay["year_c"] = (lay["year"] - 2016) / 5.0
    lay["covid_era"] = lay["year"].isin([2020, 2021, 2022]).astype(int)
    lay["post_covid"] = (lay["year"] >= 2023).astype(int)

    # Age bands
    lay["age_band"] = pd.cut(
        lay["age"], bins=[-1, 49, 64, 74, 84, 120],
        labels=["<50", "50-64", "65-74", "75-84", ">=85"]
    ).astype(str)

    # Province integer encoding + one-hot for major regions
    provs = sorted(lay["province"].unique())
    prov_map = {pr: i for i, pr in enumerate(provs)}
    lay["prov_id"] = lay["province"].map(prov_map).astype(int)

    meta = {
        "raw_n": int(raw_n),
        "n_bad_age_removed": n_bad_age,
        "n_after_clean": int(len(d)),
        "n_duty_excluded": n_duty,
        "n_lay_eligible": int(len(lay)),
        "n_bcpr_yes": int(lay["bcpr"].sum()),
        "n_bcpr_no_doc": int((lay["bcpr_raw"] == 1.0).sum()),
        "n_bcpr_unk": int((lay["bcpr_raw"] == 9.0).sum()),
        "n_doc_subcohort": int(lay["bcpr_doc"].notna().sum()),
    }
    return d, lay, meta


def build_feature_matrix(df, include_bcpr=False):
    base_cols = [
        "age", "male", "witnessed", "witness_unk",
        "loc_public", "loc_home", "loc_other_nonpub",
        "cause_cardiac", "cause_oth_med", "cause_trauma",
        "act_daily", "act_active",
        "metro", "seoul_cap", "year_c", "covid_era", "post_covid"
    ]
    if include_bcpr:
        cols = ["bcpr"] + base_cols
    else:
        cols = base_cols
    # Add province dummies (drop Seoul as reference)
    prov_dummies = pd.get_dummies(df["province"], prefix="prov", drop_first=False, dtype=float)
    keep_provs = [c for c in sorted(prov_dummies.columns) if c != "prov_Seoul"]
    X_df = pd.concat([df[cols].reset_index(drop=True), prov_dummies[keep_provs].reset_index(drop=True)], axis=1)
    return X_df.values, list(X_df.columns), base_cols


def main():
    print("=== P7-1 OHCA 17-YEAR CAUSAL FOREST + TMLE + SHAP + FAIRNESS ===")
    all_df, lay, meta = load_and_harmonize()
    print("Cohort Meta:", json.dumps(meta, indent=2))

    # ------------------------------------------------------------------
    # 1. DESCRIPTIVE EPIDEMIOLOGY & 17-YEAR TEMPORAL TREND (Table 1)
    # ------------------------------------------------------------------
    yr_rows = []
    for y, g in lay.groupby("year"):
        yr_rows.append({
            "year": int(y),
            "n_lay": int(len(g)),
            "bcpr_pct": float(g["bcpr"].mean() * 100),
            "witnessed_pct": float(g["witnessed"].mean() * 100),
            "public_pct": float(g["loc_public"].mean() * 100),
            "cardiac_pct": float(g["cause_cardiac"].mean() * 100),
            "mean_age": float(g["age"].mean()),
            "good_cpc_pct": float(g["good_cpc"].mean() * 100),
            "surv_dc_pct": float(g["surv_dc"].mean() * 100),
            "pre_rosc_pct": float(g["pre_rosc"].mean() * 100) if g["pre_rosc"].notna().any() else np.nan,
            "good_cpc_bcpr1": float(g.loc[g["bcpr"] == 1, "good_cpc"].mean() * 100),
            "good_cpc_bcpr0": float(g.loc[g["bcpr"] == 0, "good_cpc"].mean() * 100),
        })
    yr_df = pd.DataFrame(yr_rows)
    yr_df.to_csv(os.path.join(RES_DIR, "table_s1_annual_trends_2008_2024.csv"), index=False)

    # Baseline Table 1 by Bystander CPR status (with SMD)
    t1_vars = [
        ("Age (years), mean (SD)", "age", "cont"),
        ("Age >= 75 years, %", (lay["age"] >= 75).astype(int), "bin"),
        ("Male sex, %", "male", "bin"),
        ("Witnessed arrest, %", "witnessed", "bin"),
        ("Public arrest location, %", "loc_public", "bin"),
        ("Private home location, %", "loc_home", "bin"),
        ("Presumed cardiac etiology, %", "cause_cardiac", "bin"),
        ("External / traumatic etiology, %", "cause_trauma", "bin"),
        ("Metropolitan city, %", "metro", "bin"),
        ("Seoul capital area, %", "seoul_cap", "bin"),
        ("COVID-19 era (2020-2022), %", "covid_era", "bin"),
        ("Post-COVID era (2023-2024), %", "post_covid", "bin"),
        ("Outcome: Favorable neuro recovery (CPC 1-2), %", "good_cpc", "bin"),
        ("Outcome: Survival to hospital discharge (CPC 1-4), %", "surv_dc", "bin"),
        ("Outcome: Pre-hospital ROSC (2009-2024), %", "pre_rosc", "bin"),
    ]
    t1_rows = []
    m1 = (lay["bcpr"] == 1)
    m0 = (lay["bcpr"] == 0)
    for lbl, col, kind in t1_vars:
        s = lay[col] if isinstance(col, str) else col
        v_all = s.dropna()
        v1 = s[m1].dropna()
        v0 = s[m0].dropna()
        if kind == "cont":
            smd = (v1.mean() - v0.mean()) / np.sqrt(0.5 * (v1.var() + v0.var()))
            t1_rows.append({
                "characteristic": lbl,
                "overall": f"{v_all.mean():.1f} ({v_all.std():.1f})",
                "bcpr_yes": f"{v1.mean():.1f} ({v1.std():.1f})",
                "bcpr_no": f"{v0.mean():.1f} ({v0.std():.1f})",
                "smd": round(float(smd), 3),
            })
        else:
            p1, p0, pa = v1.mean(), v0.mean(), v_all.mean()
            smd = (p1 - p0) / np.sqrt(0.5 * (p1 * (1 - p1) + p0 * (1 - p0)) + 1e-12)
            t1_rows.append({
                "characteristic": lbl,
                "overall": f"{pa*100:.2f}%",
                "bcpr_yes": f"{p1*100:.2f}%",
                "bcpr_no": f"{p0*100:.2f}%",
                "smd": round(float(smd), 3),
            })
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(os.path.join(RES_DIR, "table1_baseline_characteristics.csv"), index=False)
    print("\n--- TABLE 1 HEAD ---")
    print(t1_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. 5-FOLD CROSS-FITTED TMLE + AIPW + LOGISTIC + SENSITIVITY (Table 2)
    # ------------------------------------------------------------------
    X_all, feat_names, core_feats = build_feature_matrix(lay, include_bcpr=False)
    T_all = lay["bcpr"].values

    print("\n[Step 2] Fitting 5-Fold Cross-Fitted TMLE & AIPW across endpoints and cohorts...")
    tmle_records = []

    def run_endpoint(label, sub_df, y_col, t_col="bcpr"):
        X_s, fn_s, _ = build_feature_matrix(sub_df, include_bcpr=False)
        T_s = sub_df[t_col].astype(int).values
        Y_s = sub_df[y_col].astype(int).values
        res = p7.fit_crossfitted_tmle(X_s, T_s, Y_s, n_splits=5, clip=0.02, max_iter=150, seed=42)

        # Parametric Logistic Regression AME for triangulation
        m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=1.0))
        XT = np.column_stack([T_s, X_s])
        m_lr.fit(XT, Y_s)
        X1 = XT.copy(); X1[:, 0] = 1
        X0 = XT.copy(); X0[:, 0] = 0
        ame_lr = float(np.mean(m_lr.predict_proba(X1)[:, 1] - m_lr.predict_proba(X0)[:, 1]))

        # Unobserved confounding sensitivity (Oster delta*, Cinelli-Hazlett RV, E-value)
        sens = p7.compute_confounding_sensitivity(
            Y_s.astype(float), T_s.astype(float), X_s,
            rr=res["rr_tmle"], rr_lo=res["rr_lo"], rr_hi=res["rr_hi"]
        )

        rec = {
            "cohort_endpoint": label,
            "n": res["n"],
            "n_treated": res["n_treated"],
            "ey1_pct": res["ey1_tmle"] * 100,
            "ey0_pct": res["ey0_tmle"] * 100,
            "ate_tmle_pp": res["ate_tmle"] * 100,
            "se_tmle_pp": res["se_tmle"] * 100,
            "ci_lo_pp": res["ci_lo_tmle"] * 100,
            "ci_hi_pp": res["ci_hi_tmle"] * 100,
            "p_tmle": res["p_tmle"],
            "rr_tmle": res["rr_tmle"],
            "rr_lo": res["rr_lo"],
            "rr_hi": res["rr_hi"],
            "ate_aipw_pp": res["ate_aipw"] * 100,
            "ame_logit_pp": ame_lr * 100,
            "e_value_pt": float(sens["e_value_pt"]),
            "e_value_ci": float(sens["e_value_ci"]),
            "rv_q1_pct": float(sens["rv_q1_pct"]),
            "oster_delta_star": float(sens["oster_delta_star"]),
            "ps_pct_clipped": res["ps_overlap"]["pct_clipped"],
        }
        tmle_records.append(rec)
        print(f"  {label}: N={res['n']:,} | TMLE={rec['ate_tmle_pp']:+.2f} pp (95% CI {rec['ci_lo_pp']:+.2f} to {rec['ci_hi_pp']:+.2f}), RR={rec['rr_tmle']:.3f} ({rec['rr_lo']:.3f}-{rec['rr_hi']:.3f}), AIPW={rec['ate_aipw_pp']:+.2f}, E={rec['e_value_pt']:.2f} (CI {rec['e_value_ci']:.2f}), RV={rec['rv_q1_pct']:.2f}%")
        return res, X_s, fn_s

    # Primary: Full Lay-Eligible 2008-2024 -> CPC 1-2
    res_primary, X_prim, fn_prim = run_endpoint("Primary: Lay-Eligible (2008-2024) -> Favorable Neuro (CPC 1-2)", lay, "good_cpc")
    # Secondary 1: Survival to Discharge (CPC 1-4)
    res_surv, _, _ = run_endpoint("Secondary: Lay-Eligible (2008-2024) -> Survival to Discharge", lay, "surv_dc")
    # Secondary 2: Pre-hospital ROSC (2009-2024)
    lay_rosc = lay[lay["pre_rosc"].notna()].copy()
    res_rosc, _, _ = run_endpoint("Secondary: Lay-Eligible (2009-2024) -> Pre-hospital ROSC", lay_rosc, "pre_rosc")
    # Sensitivity A: Strictly Documented Exposure (bcpr=2 vs bcpr=1 only, excluding bcpr=9 unknown)
    lay_doc = lay[lay["bcpr_doc"].notna()].copy()
    res_doc, X_doc, fn_doc = run_endpoint("Sensitivity A: Strictly Documented BCPR (Yes vs Explicit No) -> CPC 1-2", lay_doc, "good_cpc", t_col="bcpr_doc")
    # Sensitivity B: Modern Era (2016-2024, standardized bcpr=8 separation)
    lay_mod = lay[lay["year"] >= 2016].copy()
    run_endpoint("Sensitivity B: Modern Era (2016-2024) -> CPC 1-2", lay_mod, "good_cpc")
    # Sensitivity C: Utstein Core (Witnessed + Presumed Cardiac)
    lay_ut = lay[(lay["witnessed"] == 1) & (lay["cause_cardiac"] == 1)].copy()
    run_endpoint("Sensitivity C: Utstein Core (Witnessed Cardiac) -> CPC 1-2", lay_ut, "good_cpc")
    # Sensitivity D: Strict Documented Cohort -> Survival to Discharge
    run_endpoint("Sensitivity D: Strictly Documented BCPR -> Survival to Discharge", lay_doc, "surv_dc", t_col="bcpr_doc")

    t2_df = pd.DataFrame(tmle_records)
    t2_df.to_csv(os.path.join(RES_DIR, "table2_tmle_aipw_sensitivity.csv"), index=False)

    # ------------------------------------------------------------------
    # 3. HONEST CAUSAL FOREST CATE (Primary Cohort N=441,252 + Doc Validation)
    # ------------------------------------------------------------------
    print("\n[Step 3] Fitting Honest Subsampled Causal Forest (B=150 trees) for CATE heterogeneity...")
    # Use core interpretable clinical features for CATE forest (17 clinical/geo/era features)
    X_cf_core = lay[core_feats].values
    cf_res = p7.fit_honest_causal_forest_cate(
        X_cf_core, res_primary["psi_dr"], core_feats,
        n_trees=150, subsample_frac=0.25, max_depth=5, min_samples_leaf=150, seed=42
    )
    lay["cate_hat"] = cf_res["tau_hat"] * 100.0  # in percentage points
    lay["cate_q"] = cf_res["quintile"]

    print("  BLP Calibration:", json.dumps(cf_res["blp_calibration"], indent=2))
    print(f"  GATES Q5 - Q1 = {cf_res['q5_q1_diff']*100:+.2f} pp (SE={cf_res['q5_q1_se']*100:.2f}, P={cf_res['q5_q1_p']:.3e})")
    print(f"  AUTOC = {cf_res['autoc']*100:+.2f} pp (95% CI {cf_res['autoc_ci_lo']*100:+.2f} to {cf_res['autoc_ci_hi']*100:+.2f}, P={cf_res['autoc_p']:.3e})")
    print("\n  GATES Quintiles (pp):")
    gates_out = cf_res["gates"].copy()
    for c in ["pred_cate_mean", "dr_gate", "se", "ci_lo", "ci_hi"]:
        gates_out[c] = gates_out[c] * 100.0
    print(gates_out.to_string(index=False))

    # Also validate CATE heterogeneity in Strictly Documented Cohort (bcpr=2 vs 1)
    cf_doc = p7.fit_honest_causal_forest_cate(
        lay_doc[core_feats].values, res_doc["psi_dr"], core_feats,
        n_trees=100, subsample_frac=0.40, max_depth=5, min_samples_leaf=100, seed=42
    )
    print(f"  [Doc-Cohort Validation] BLP beta2={cf_doc['blp_calibration']['beta2_het_loading']:.3f} (P={cf_doc['blp_calibration']['beta2_p']:.3e}), Q5-Q1={cf_doc['q5_q1_diff']*100:+.2f} pp, AUTOC={cf_doc['autoc']*100:+.2f} pp")

    # Profile of Q1 vs Q5 responders (CLAN - Classification Analysis, Chernozhukov 2018)
    clan_rows = []
    for q in [1, 2, 3, 4, 5]:
        g = lay[lay["cate_q"] == q]
        dr_q = float(gates_out.loc[gates_out["quintile"] == q, "dr_gate"].values[0])
        lo_q = float(gates_out.loc[gates_out["quintile"] == q, "ci_lo"].values[0])
        hi_q = float(gates_out.loc[gates_out["quintile"] == q, "ci_hi"].values[0])
        clan_rows.append({
            "quintile": f"Q{q}",
            "n": int(len(g)),
            "dr_gate_pp": dr_q,
            "ci_lo_pp": lo_q,
            "ci_hi_pp": hi_q,
            "mean_age": float(g["age"].mean()),
            "male_pct": float(g["male"].mean() * 100),
            "witnessed_pct": float(g["witnessed"].mean() * 100),
            "public_pct": float(g["loc_public"].mean() * 100),
            "home_pct": float(g["loc_home"].mean() * 100),
            "cardiac_pct": float(g["cause_cardiac"].mean() * 100),
            "trauma_pct": float(g["cause_trauma"].mean() * 100),
            "metro_pct": float(g["metro"].mean() * 100),
            "actual_bcpr_pct": float(g["bcpr"].mean() * 100),
            "obs_good_cpc_pct": float(g["good_cpc"].mean() * 100),
        })
    clan_df = pd.DataFrame(clan_rows)
    clan_df.to_csv(os.path.join(RES_DIR, "table3_gates_clan_quintiles.csv"), index=False)
    print("\n--- TABLE 3 GATES + CLAN PROFILE ---")
    print(clan_df[["quintile", "dr_gate_pp", "mean_age", "witnessed_pct", "public_pct", "cardiac_pct", "actual_bcpr_pct", "obs_good_cpc_pct"]].to_string(index=False))

    # Clinical Subgroup DR-CATEs (exact subgroup DR-AIPW means + SEs)
    psi_pp = res_primary["psi_dr"] * 100.0
    sub_defs = [
        ("Age", "<50 years", lay["age"] < 50),
        ("Age", "50-64 years", (lay["age"] >= 50) & (lay["age"] < 65)),
        ("Age", "65-74 years", (lay["age"] >= 65) & (lay["age"] < 75)),
        ("Age", "75-84 years", (lay["age"] >= 75) & (lay["age"] < 85)),
        ("Age", ">=85 years", lay["age"] >= 85),
        ("Sex", "Male", lay["male"] == 1),
        ("Sex", "Female", lay["male"] == 0),
        ("Witness Status", "Witnessed", lay["witnessed"] == 1),
        ("Witness Status", "Unwitnessed", (lay["witnessed"] == 0) & (lay["witness_unk"] == 0)),
        ("Location", "Public place", lay["loc_public"] == 1),
        ("Location", "Private home", lay["loc_home"] == 1),
        ("Location", "Other non-public (nursing/etc.)", lay["loc_other_nonpub"] == 1),
        ("Etiology", "Presumed cardiac", lay["cause_cardiac"] == 1),
        ("Etiology", "Other medical disease", lay["cause_oth_med"] == 1),
        ("Etiology", "External / traumatic", lay["cause_trauma"] == 1),
        ("Geography", "Metropolitan city", lay["metro"] == 1),
        ("Geography", "Non-metropolitan province", lay["metro"] == 0),
        ("Era", "Pre-COVID (2008-2019)", lay["year"] <= 2019),
        ("Era", "COVID-19 (2020-2022)", lay["covid_era"] == 1),
        ("Era", "Post-COVID (2023-2024)", lay["post_covid"] == 1),
    ]
    sub_rows = []
    for axis, lbl, m in sub_defs:
        m = np.asarray(m, dtype=bool)
        v = psi_pp[m]
        est = float(v.mean())
        se = float(v.std(ddof=1) / np.sqrt(len(v)))
        sub_rows.append({
            "axis": axis,
            "subgroup": lbl,
            "n": int(m.sum()),
            "bcpr_pct": float(lay.loc[m, "bcpr"].mean() * 100),
            "good_cpc_pct": float(lay.loc[m, "good_cpc"].mean() * 100),
            "cate_dr_pp": est,
            "se_pp": se,
            "ci_lo_pp": est - 1.96 * se,
            "ci_hi_pp": est + 1.96 * se,
            "pred_cf_pp": float(lay.loc[m, "cate_hat"].mean()),
        })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(os.path.join(RES_DIR, "table_s2_subgroup_cates.csv"), index=False)
    print("\n--- CLINICAL SUBGROUP CATEs ---")
    print(sub_df[["axis", "subgroup", "n", "bcpr_pct", "cate_dr_pp", "ci_lo_pp", "ci_hi_pp"]].to_string(index=False))

    toc_out = cf_res["toc"].copy()
    for c in ["top_ate", "toc", "se", "ci_lo", "ci_hi"]:
        toc_out[c] = toc_out[c] * 100.0
    toc_out.to_csv(os.path.join(RES_DIR, "toc_curve_targeting.csv"), index=False)
    cf_res["blp_features"].to_csv(os.path.join(RES_DIR, "blp_cate_drivers.csv"), index=False)

    # ------------------------------------------------------------------
    # 4. EXPLAINABLE ML, TEMPORAL & 17-PROVINCE LOPO CALIBRATION, SHAP & FAIRNESS
    # ------------------------------------------------------------------
    print("\n[Step 4] Temporal Holdout (2008-2021 -> 2022-2024) Explainable ML & Calibration...")
    X_pred, pred_feats, _ = build_feature_matrix(lay, include_bcpr=True)
    y_pred = lay["good_cpc"].values
    tr_mask = (lay["year"] <= 2021).values
    te_mask = (lay["year"] >= 2022).values

    # Fit 3 models: HistGradientBoosting (primary), Random Forest, Logistic Regression
    m_hgb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=6, learning_rate=0.05,
        min_samples_leaf=80, l2_regularization=1.0, random_state=42
    )
    m_hgb.fit(X_pred[tr_mask], y_pred[tr_mask])
    p_hgb = m_hgb.predict_proba(X_pred[te_mask])[:, 1]

    m_rf = RandomForestClassifier(
        n_estimators=120, max_depth=12, min_samples_leaf=50,
        n_jobs=-1, random_state=42
    )
    m_rf.fit(X_pred[tr_mask], y_pred[tr_mask])
    p_rf = m_rf.predict_proba(X_pred[te_mask])[:, 1]

    m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=400, C=1.0))
    m_lr.fit(X_pred[tr_mask], y_pred[tr_mask])
    p_lr = m_lr.predict_proba(X_pred[te_mask])[:, 1]

    # Stacked Super Learner (0.65 HGB + 0.20 RF + 0.15 LR)
    p_sl = 0.65 * p_hgb + 0.20 * p_rf + 0.15 * p_lr

    model_metrics = []
    for mname, probs in [
        ("Super Learner Ensemble (HGB+RF+LR)", p_sl),
        ("HistGradientBoosting (Primary ML)", p_hgb),
        ("Random Forest", p_rf),
        ("Logistic Regression (Benchmark)", p_lr),
    ]:
        cm = p7.compute_calibration_metrics(y_pred[te_mask], probs, n_bins=10)
        cm["model"] = mname
        model_metrics.append(cm)
        print(f"  {mname}: AUROC={cm['auroc']:.4f}, AUPRC={cm['auprc']:.4f}, Brier={cm['brier']:.4f}, O/E={cm['oe_ratio']:.3f}, CITL={cm['citl']:+.3f}, Slope={cm['cal_slope']:.3f}, ECE={cm['ece']:.4f}")

    # Save model metrics & calibration curve + decision curve
    pd.DataFrame([{k: v for k, v in m.items() if k != "cal_curve"} for m in model_metrics]).to_csv(
        os.path.join(RES_DIR, "table4a_temporal_ml_benchmark.csv"), index=False
    )
    pd.DataFrame(model_metrics[1]["cal_curve"]).to_csv(os.path.join(RES_DIR, "cal_curve_hgb_temporal.csv"), index=False)
    dca_hgb = p7.compute_decision_curve(y_pred[te_mask], p_hgb, thresholds=np.linspace(0.01, 0.35, 35))
    dca_lr = p7.compute_decision_curve(y_pred[te_mask], p_lr, thresholds=np.linspace(0.01, 0.35, 35))
    dca_hgb["nb_logit"] = dca_lr["nb_model"]
    dca_hgb.to_csv(os.path.join(RES_DIR, "decision_curve_temporal.csv"), index=False)

    # Interventional Marginal Shapley Values (SHAP) on n=4,000 held-out 2022-2024 cases
    print("\n[Step 5] Computing Interventional Marginal Shapley Values (n=4,000, antithetic permutations)...")
    rng = np.random.default_rng(42)
    te_idx = np.where(te_mask)[0]
    tr_idx = np.where(tr_mask)[0]
    eval_idx = rng.choice(te_idx, size=4000, replace=False)
    bg_idx = rng.choice(tr_idx, size=1000, replace=False)
    # Use clean 18-feature HGB (without 16 individual province dummies, keeping metro + seoul_cap) for clean SHAP interpretability
    shap_feats = ["bcpr"] + core_feats
    m_hgb_shap = HistGradientBoostingClassifier(
        max_iter=200, max_depth=6, learning_rate=0.05,
        min_samples_leaf=80, l2_regularization=1.0, random_state=42
    )
    X_s_all = lay[shap_feats].values
    m_hgb_shap.fit(X_s_all[tr_mask], y_pred[tr_mask])
    shap_vals, shap_sum = p7.compute_interventional_shap(
        m_hgb_shap, X_s_all[eval_idx], X_s_all[bg_idx], shap_feats, n_perm=18, seed=42
    )
    shap_sum.to_csv(os.path.join(RES_DIR, "shap_global_importance.csv"), index=False)
    # Save sample of individual SHAP + feature values for beeswarm/dependence plotting
    shap_df_save = pd.DataFrame(shap_vals, columns=[f"shap_{c}" for c in shap_feats])
    for c in shap_feats:
        shap_df_save[f"val_{c}"] = lay.iloc[eval_idx][c].values
    shap_df_save.to_csv(os.path.join(RES_DIR, "shap_individual_4000.csv"), index=False)
    print("  Top 10 SHAP Features (Probability scale):")
    print(shap_sum.head(10).to_string(index=False))

    # 17-Province Spatial Leave-One-Province-Out (LOPO) Validation
    print("\n[Step 6] Running 17-Province Spatial Leave-One-Province-Out (LOPO) Calibration...")
    lopo_rows = []
    # Use clinical + era features (without province dummies so model generalizes to unseen province!)
    X_spatial = lay[["bcpr", "age", "male", "witnessed", "witness_unk",
                     "loc_public", "loc_home", "loc_other_nonpub",
                     "cause_cardiac", "cause_oth_med", "cause_trauma",
                     "act_daily", "act_active", "year_c", "covid_era", "post_covid"]].values
    for prov in sorted(lay["province"].unique()):
        m_p = (lay["province"] == prov).values
        m_not = ~m_p
        m_lopo = HistGradientBoostingClassifier(
            max_iter=150, max_depth=6, learning_rate=0.05,
            min_samples_leaf=80, l2_regularization=1.0, random_state=42
        )
        m_lopo.fit(X_spatial[m_not], y_pred[m_not])
        p_out = m_lopo.predict_proba(X_spatial[m_p])[:, 1]
        cm = p7.compute_calibration_metrics(y_pred[m_p], p_out, n_bins=5)
        lopo_rows.append({
            "province": prov,
            "metro": int(prov in METRO_SET),
            "n": cm["n"],
            "obs_cpc12_pct": cm["prevalence"] * 100,
            "pred_cpc12_pct": float(p_out.mean() * 100),
            "bcpr_pct": float(lay.loc[m_p, "bcpr"].mean() * 100),
            "auroc": cm["auroc"],
            "brier": cm["brier"],
            "oe_ratio": cm["oe_ratio"],
            "citl": cm["citl"],
            "cal_slope": cm["cal_slope"],
            "ece": cm["ece"],
            "mean_cate_pp": float(lay.loc[m_p, "cate_hat"].mean()),
        })
    lopo_df = pd.DataFrame(lopo_rows).sort_values("oe_ratio", ascending=False).reset_index(drop=True)
    lopo_df.to_csv(os.path.join(RES_DIR, "table_s3_lopo_17provinces.csv"), index=False)
    print(lopo_df[["province", "n", "obs_cpc12_pct", "pred_cpc12_pct", "oe_ratio", "auroc", "citl", "mean_cate_pp"]].to_string(index=False))

    # Subgroup Algorithmic Fairness Audit on Held-Out 2022-2024 Temporal Test Set
    print("\n[Step 7] Running Subgroup Algorithmic Fairness Audit (2022-2024 Temporal Holdout)...")
    te_df = lay.iloc[te_idx].copy()
    fair_dict = {
        "Sex": np.where(te_df["male"] == 1, "Male", "Female"),
        "Age Band": te_df["age_band"].values,
        "Geography": np.where(te_df["metro"] == 1, "Metropolitan", "Non-Metro Province"),
        "Arrest Location": np.where(te_df["loc_public"] == 1, "Public Place",
                           np.where(te_df["loc_home"] == 1, "Private Home", "Other/Unknown")),
        "Bystander CPR": np.where(te_df["bcpr"] == 1, "Bystander CPR", "No Bystander CPR"),
    }
    fair_df = p7.audit_subgroup_fairness(y_pred[te_mask], p_hgb, fair_dict, thresh=0.05)
    fair_df.to_csv(os.path.join(RES_DIR, "table4b_subgroup_algorithmic_fairness.csv"), index=False)
    print(fair_df[["axis", "subgroup", "n", "auroc", "oe_ratio", "ece", "tpr", "eo_gap_axis"]].to_string(index=False))

    # Save master JSON summary for manuscript builder
    summary = {
        "meta": meta,
        "blp_calibration": cf_res["blp_calibration"],
        "blp_calibration_doc": cf_doc["blp_calibration"],
        "q5_q1_diff_pp": float(cf_res["q5_q1_diff"] * 100),
        "q5_q1_se_pp": float(cf_res["q5_q1_se"] * 100),
        "q5_q1_p": float(cf_res["q5_q1_p"]),
        "q5_q1_doc_pp": float(cf_doc["q5_q1_diff"] * 100),
        "autoc_pp": float(cf_res["autoc"] * 100),
        "autoc_ci_lo_pp": float(cf_res["autoc_ci_lo"] * 100),
        "autoc_ci_hi_pp": float(cf_res["autoc_ci_hi"] * 100),
        "autoc_p": float(cf_res["autoc_p"]),
        "autoc_doc_pp": float(cf_doc["autoc"] * 100),
        "temporal_train_n": int(tr_mask.sum()),
        "temporal_test_n": int(te_mask.sum()),
        "lopo_auroc_mean": float(lopo_df["auroc"].mean()),
        "lopo_auroc_min": float(lopo_df["auroc"].min()),
        "lopo_auroc_max": float(lopo_df["auroc"].max()),
        "lopo_oe_min": float(lopo_df["oe_ratio"].min()),
        "lopo_oe_max": float(lopo_df["oe_ratio"].max()),
        "lopo_metro_oe": float(lopo_df.loc[lopo_df["metro"] == 1, "oe_ratio"].mean()),
        "lopo_nonmetro_oe": float(lopo_df.loc[lopo_df["metro"] == 0, "oe_ratio"].mean()),
    }
    with open(os.path.join(RES_DIR, "p7_01_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== P7-1 ANALYSIS COMPLETE ===")


if __name__ == "__main__":
    main()
