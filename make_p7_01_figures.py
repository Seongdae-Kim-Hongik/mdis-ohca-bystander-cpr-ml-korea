#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate 4 Publication-Grade 300-DPI PNG + Vector PDF Figures for P7-1 (Academic Emergency Medicine)
Eye-QC v2: Zero overlaps, generous margins, clean legends outside data regions.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "02_results")
FIG = os.path.join(BASE, "03_figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1B365D"
TEAL = "#008080"
CORAL = "#C84B31"
AMBER = "#D9822B"
SLATE = "#5B6C7D"


def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG, f"{stem}.png"), dpi=300, bbox_inches="tight", pad_inches=0.20)
    fig.savefig(os.path.join(FIG, f"{stem}.pdf"), bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)
    print(f"Saved {stem}.png & .pdf")


# ==============================================================================
# FIGURE 1: 17-Year Epidemiology + Cross-Fitted TMLE Forest Plot
# ==============================================================================
yr = pd.read_csv(os.path.join(RES, "table_s1_annual_trends_2008_2024.csv"))
t2 = pd.read_csv(os.path.join(RES, "table2_tmle_aipw_sensitivity.csv"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.6), gridspec_kw={"width_ratios": [1.0, 1.05]})
fig.subplots_adjust(wspace=0.72)

ax1.axvspan(2019.6, 2022.4, color="#F3E5E5", alpha=0.65, zorder=0)
ax1.text(2021.0, 13.0, "COVID-19\nEra", ha="center", va="top", fontsize=8.0, color=CORAL, fontweight="bold")

l1, = ax1.plot(yr["year"], yr["good_cpc_bcpr1"], marker="o", ms=4.5, lw=2.2, color=TEAL, label="CPC 1–2: Bystander CPR")
l2, = ax1.plot(yr["year"], yr["good_cpc_bcpr0"], marker="s", ms=4.0, lw=2.0, color=SLATE, ls="--", label="CPC 1–2: No Bystander CPR")
ax1.fill_between(yr["year"], yr["good_cpc_bcpr0"], yr["good_cpc_bcpr1"], color=TEAL, alpha=0.10)
ax1.set_xlabel("Calendar Year")
ax1.set_ylabel("Favorable Neurological Recovery, CPC 1–2 (%)", color=NAVY)
ax1.set_ylim(0, 13.8)
ax1.set_xlim(2007.4, 2024.9)
ax1.set_xticks(range(2008, 2025, 2))
ax1.grid(axis="y", ls=":", alpha=0.45)

ax1r = ax1.twinx()
ax1r.spines["top"].set_visible(False)
ax1r.bar(yr["year"], yr["bcpr_pct"], width=0.55, color=NAVY, alpha=0.16)
ax1r.set_ylabel("Lay Bystander CPR Uptake (%)", color=NAVY, labelpad=8)
ax1r.set_ylim(0, 44)
ax1r.tick_params(axis="y", colors=NAVY)

ax1.annotate("11.4%", xy=(2024, 11.40), xytext=(2022.6, 12.15), fontsize=8.5, fontweight="bold", color=TEAL)
ax1.annotate("3.4%", xy=(2024, 3.36), xytext=(2022.6, 3.95), fontsize=8.5, fontweight="bold", color=SLATE)
ax1r.annotate("BCPR 30.1%\n(2024)", xy=(2024, 30.1), xytext=(2016.2, 37.5), fontsize=7.9, fontweight="bold", color=NAVY,
              arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9, connectionstyle="arc3,rad=-0.12"))

handles = [l1, l2, mpatches.Patch(color=NAVY, alpha=0.22, label="Lay Bystander CPR Uptake (%)")]
ax1.legend(handles=handles, loc="upper left", fontsize=8.2, borderaxespad=0.3)
ax1.set_title("A. 17-Year National OHCA Trends (N = 441,252)", loc="left", pad=10)

short_labels = [
    "Primary: CPC 1–2\n(2008–2024, N = 441,252)",
    "Secondary: Survival\n(2008–2024, N = 441,252)",
    "Secondary: Pre-Hosp ROSC\n(2009–2024, N = 421,988)",
    "Sens. A: Documented BCPR\n(Yes vs No, N = 110,037)",
    "Sens. B: Modern Era\n(2016–2024, N = 247,572)",
    "Sens. C: Utstein Cardiac\n(Witnessed, N = 139,748)",
    "Sens. D: Doc. BCPR → Surv.\n(Yes vs No, N = 110,037)",
]
y_pos = np.arange(len(t2))[::-1]
colors_b = [CORAL, NAVY, NAVY, TEAL, TEAL, AMBER, SLATE]

ax2.axvline(0, color="#888888", lw=1.0, ls="--")
for i, row in t2.iterrows():
    yp = y_pos[i]
    ax2.errorbar(
        row["ate_tmle_pp"], yp,
        xerr=[[row["ate_tmle_pp"] - row["ci_lo_pp"]], [row["ci_hi_pp"] - row["ate_tmle_pp"]]],
        fmt="o", color=colors_b[i], ecolor=colors_b[i], elinewidth=2.2, capsize=4, ms=7.2, zorder=3
    )
    txt = f"+{row['ate_tmle_pp']:.2f} pp  (RR {row['rr_tmle']:.2f}, E={row['e_value_pt']:.2f})"
    ax2.text(row["ci_hi_pp"] + 0.20, yp, txt, va="center", ha="left", fontsize=8.2,
             fontweight="bold" if i in (0, 5) else "normal", color="#222222")

ax2.set_yticks(y_pos)
ax2.set_yticklabels(short_labels, fontsize=8.1)
ax2.set_xlim(0, 11.2)
ax2.set_xlabel("5-Fold Cross-Fitted TMLE Average Treatment Effect (pp)")
ax2.grid(axis="x", ls=":", alpha=0.45)
ax2.set_title("B. Cross-Fitted TMLE Effects & Confounding Sensitivity", loc="left", pad=10)

save_fig(fig, "Figure1_OHCA_17yr_Epidemiology_TMLE")

# ==============================================================================
# FIGURE 2: Honest Causal Forest GATES, TOC/AUTOC, and Clinical Subgroup CATEs
# ==============================================================================
clan = pd.read_csv(os.path.join(RES, "table3_gates_clan_quintiles.csv"))
toc = pd.read_csv(os.path.join(RES, "toc_curve_targeting.csv"))
sub = pd.read_csv(os.path.join(RES, "table_s2_subgroup_cates.csv"))

fig = plt.figure(figsize=(16.2, 5.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.22], wspace=0.48)
axA = fig.add_subplot(gs[0, 0])
axB = fig.add_subplot(gs[0, 1])
axC = fig.add_subplot(gs[0, 2])

# Panel A: GATES Q1-Q5
qx = np.arange(5)
bar_cols = ["#9EB2C6", "#6D8EB0", "#3D6C9A", "#1E5180", CORAL]
axA.bar(qx, clan["dr_gate_pp"], width=0.58, color=bar_cols, edgecolor="none", zorder=2)
axA.errorbar(qx, clan["dr_gate_pp"],
             yerr=[clan["dr_gate_pp"] - clan["ci_lo_pp"], clan["ci_hi_pp"] - clan["dr_gate_pp"]],
             fmt="none", ecolor="#222222", elinewidth=1.4, capsize=3.5, zorder=3)
for i, r in clan.iterrows():
    axA.text(i, r["ci_hi_pp"] + 0.28, f"+{r['dr_gate_pp']:.2f}", ha="center", va="bottom",
             fontsize=8.3, fontweight="bold", color=CORAL if i == 4 else NAVY)

axA.set_xticks(qx)
axA.set_xticklabels(["Q1\n(Lowest)", "Q2", "Q3", "Q4", "Q5\n(Highest)"])
axA.set_ylabel("Doubly-Robust Group ATE on CPC 1–2 (pp)")
axA.set_ylim(0, 14.5)
axA.grid(axis="y", ls=":", alpha=0.45)
axA.text(0.03, 0.96, "BLP β₂ = 1.87 (P < 10⁻²⁰⁰)\nQ5 − Q1 = +10.16 pp (27.2×)\nQ5 NNT = 9.5 | 72.1% missed",
         transform=axA.transAxes, ha="left", va="top", fontsize=7.7,
         bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FC", ec="#B8C5D6", lw=0.9))
axA.set_title("A. Causal Forest GATES (Quintiles)", loc="left", pad=10)

# Panel B: TOC Curve
axB.axhline(0, color="#777777", lw=1.0, ls="--", label="Uniform Allocation (TOC = 0)")
axB.plot(toc["q"] * 100, toc["toc"], marker="o", ms=4.5, lw=2.3, color=TEAL, label="Causal Forest Priority Rule")
axB.fill_between(toc["q"] * 100, toc["ci_lo"], toc["ci_hi"], color=TEAL, alpha=0.18)
axB.set_xlabel("Top Priority Fraction Targeted, q (%)")
axB.set_ylabel("Targeting Operator Characteristic, TOC(q) (pp)")
axB.set_xlim(3, 102)
axB.set_ylim(-0.8, 12.8)
axB.grid(True, ls=":", alpha=0.45)
axB.text(0.32, 0.89, "AUTOC = +3.52 pp\n(95% CI: +3.30 to +3.74)\nP < 0.001\nTop 10% TOC = +10.50 pp",
         transform=axB.transAxes, ha="left", va="top", fontsize=8.0,
         bbox=dict(boxstyle="round,pad=0.35", fc="#F2FAF9", ec=TEAL, lw=0.9))
axB.legend(loc="lower left", fontsize=8.0)
axB.set_title("B. Targeting Efficiency (TOC & AUTOC)", loc="left", pad=10)

# Panel C: Selected Key Clinical Subgroups Forest Plot
order_lbls = [
    "50-64 years", "<50 years", "65-74 years", "75-84 years", ">=85 years",
    "Witnessed", "Unwitnessed", "Public place", "Private home",
    "Presumed cardiac", "External / traumatic", "Male", "Female",
    "Metropolitan city", "Non-metropolitan province", "Post-COVID (2023-2024)"
]
sel_sub = sub[sub["subgroup"].isin(order_lbls)].copy()
sel_sub["ord"] = sel_sub["subgroup"].apply(lambda x: order_lbls.index(x))
sel_sub = sel_sub.sort_values("ord").reset_index(drop=True)
yc = np.arange(len(sel_sub))[::-1]

axC.axvline(3.24, color=CORAL, lw=1.3, ls="--", alpha=0.85, label="Overall TMLE (+3.24 pp)")
axC.axvline(0, color="#888888", lw=0.8, ls=":")
for i, r in sel_sub.iterrows():
    yp = yc[i]
    c_dot = CORAL if r["cate_dr_pp"] >= 4.5 else (TEAL if r["cate_dr_pp"] >= 2.5 else SLATE)
    axC.errorbar(r["cate_dr_pp"], yp,
                 xerr=[[r["cate_dr_pp"] - r["ci_lo_pp"]], [r["ci_hi_pp"] - r["cate_dr_pp"]]],
                 fmt="o", color=c_dot, ecolor=c_dot, elinewidth=1.6, capsize=2.8, ms=5.2)
    axC.text(r["ci_hi_pp"] + 0.14, yp, f"+{r['cate_dr_pp']:.2f}", va="center", ha="left", fontsize=7.7, color="#222222")

axC.set_yticks(yc)
axC.set_yticklabels([x.replace("Non-metropolitan province", "Non-metro province") for x in sel_sub["subgroup"]], fontsize=8.0)
axC.set_xlim(-0.2, 7.6)
axC.set_ylim(-0.9, len(sel_sub) - 0.1)
axC.set_xlabel("Subgroup Doubly-Robust CATE on CPC 1–2 (pp)")
axC.grid(axis="x", ls=":", alpha=0.45)
axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8.2)
axC.set_title("C. Clinical & Geographic Subgroup CATEs", loc="left", pad=10)

save_fig(fig, "Figure2_CausalForest_GATES_TOC_Subgroups")

# ==============================================================================
# FIGURE 3: Interventional SHAP, Temporal Holdout Calibration & Decision Curve
# ==============================================================================
shap_sum = pd.read_csv(os.path.join(RES, "shap_global_importance.csv")).head(10).copy()
cal_hgb = pd.read_csv(os.path.join(RES, "cal_curve_hgb_temporal.csv"))
dca = pd.read_csv(os.path.join(RES, "decision_curve_temporal.csv"))

feat_label_map = {
    "age": "Patient Age (years)",
    "witnessed": "Witnessed Arrest",
    "cause_cardiac": "Presumed Cardiac Etiology",
    "bcpr": "Lay Bystander CPR",
    "year_c": "Calendar Year Trend",
    "loc_home": "Private Home Location",
    "loc_public": "Public Arrest Location",
    "male": "Male Sex",
    "act_active": "Active / Physical Activity",
    "metro": "Metropolitan City",
}
shap_sum["label"] = shap_sum["feature"].map(lambda x: feat_label_map.get(x, x))

fig = plt.figure(figsize=(15.4, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.0], wspace=0.34)
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[0, 2])

ys = np.arange(len(shap_sum))[::-1]
cols_s = [TEAL if c >= 0 else CORAL for c in shap_sum["corr_with_feature"]]
ax1.barh(ys, shap_sum["mean_abs_shap"] * 100.0, height=0.64, color=cols_s, alpha=0.90)
for i, r in shap_sum.iterrows():
    sign_txt = "(+)" if r["corr_with_feature"] >= 0 else "(−)"
    ax1.text(r["mean_abs_shap"] * 100.0 + 0.06, ys[i],
             f"{r['mean_abs_shap']*100:.2f} pp {sign_txt}", va="center", ha="left", fontsize=7.9)
ax1.set_yticks(ys)
ax1.set_yticklabels(shap_sum["label"], fontsize=8.3)
ax1.set_xlim(0, 3.40)
ax1.set_xlabel("Mean |Interventional SHAP| on P(CPC 1–2) (pp)")
ax1.grid(axis="x", ls=":", alpha=0.45)
p_pos = mpatches.Patch(color=TEAL, label="Higher value → higher CPC 1–2")
p_neg = mpatches.Patch(color=CORAL, label="Higher value → lower CPC 1–2")
ax1.legend(handles=[p_pos, p_neg], loc="lower right", fontsize=7.7)
ax1.set_title("A. Interventional SHAP Attribution (n = 4,000)", loc="left", pad=10)

# Panel B: Temporal Holdout Calibration (expanded ylim so top decile sits cleanly below info box)
ax2.plot([0, 0.36], [0, 0.36], ls="--", color="#666666", lw=1.2, label="Perfect Calibration (45°)")
ax2.plot(cal_hgb["pred"], cal_hgb["obs"], marker="o", ms=5.5, lw=2.2, color=NAVY,
         label="HistGB ML (AUROC 0.885, ECE 0.007)")
ax2.set_xlabel("Predicted Probability of CPC 1–2")
ax2.set_ylabel("Observed Proportion of CPC 1–2")
ax2.set_xlim(-0.01, 0.36)
ax2.set_ylim(-0.01, 0.48)
ax2.grid(True, ls=":", alpha=0.45)
ax2.text(0.03, 0.97,
         "Temporal Holdout (2022–2024, N = 85,879)\n"
         "• Super Learner: AUC 0.885 | O/E 1.01 | ECE 0.007\n"
         "• HistGB ML:     AUC 0.885 | O/E 1.17 | ECE 0.007\n"
         "• Random Forest: AUC 0.882 | O/E 1.15 | ECE 0.013\n"
         "• Logistic Reg.: AUC 0.864 | O/E 0.58 | ECE 0.038",
         transform=ax2.transAxes, ha="left", va="top", fontsize=7.3, family="monospace",
         bbox=dict(boxstyle="round,pad=0.35", fc="#F7F9FC", ec="#B8C5D6", lw=0.9))
ax2.legend(loc="lower right", fontsize=7.8)
ax2.set_title("B. Temporal Calibration (2008–21 → 2022–24)", loc="left", pad=10)

# Panel C: Decision Curve Analysis
ax3.plot(dca["threshold"] * 100, dca["nb_model"] * 100, lw=2.3, color=TEAL, label="HistGB ML Model")
ax3.plot(dca["threshold"] * 100, dca["nb_logit"] * 100, lw=1.9, ls="-.", color=AMBER, label="Logistic Regression")
ax3.plot(dca["threshold"] * 100, dca["nb_all"] * 100, lw=1.4, ls="--", color=SLATE, label="Treat All")
ax3.axhline(0, lw=1.2, ls=":", color="#444444", label="Treat None")
ax3.set_xlabel("Decision Threshold Probability (%)")
ax3.set_ylabel("Net Benefit (per 100 OHCA patients)")
ax3.set_xlim(1, 30)
ax3.set_ylim(-0.5, 5.2)
ax3.grid(True, ls=":", alpha=0.45)
ax3.legend(loc="upper right", fontsize=8.0)
ax3.set_title("C. Decision Curve Analysis (Clinical Utility)", loc="left", pad=10)

save_fig(fig, "Figure3_ExplainableML_SHAP_Calibration_DCA")

# ==============================================================================
# FIGURE 4: 17-Province Spatial LOPO Calibration & Subgroup Algorithmic Fairness
# ==============================================================================
lopo = pd.read_csv(os.path.join(RES, "table_s3_lopo_17provinces.csv")).sort_values("oe_ratio", ascending=True).reset_index(drop=True)
fair = pd.read_csv(os.path.join(RES, "table4b_subgroup_algorithmic_fairness.csv"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.6), gridspec_kw={"width_ratios": [1.06, 1.06]})
fig.subplots_adjust(wspace=0.42)

yp = np.arange(len(lopo))
ax1.axvline(1.0, color="#444444", lw=1.2, ls="--")
for i, r in lopo.iterrows():
    col = TEAL if r["metro"] == 1 else CORAL
    ax1.hlines(i, 1.0, r["oe_ratio"], color=col, lw=2.4, alpha=0.85)
    ax1.scatter(r["oe_ratio"], i, color=col, s=55, zorder=3)
    if r["oe_ratio"] >= 1.0:
        ax1.text(r["oe_ratio"] + 0.018, i, f"{r['oe_ratio']:.2f} (AUC {r['auroc']:.3f})",
                 va="center", ha="left", fontsize=7.6, color="#222222")
    else:
        ax1.text(r["oe_ratio"] - 0.018, i, f"{r['oe_ratio']:.2f} (AUC {r['auroc']:.3f})",
                 va="center", ha="right", fontsize=7.6, color="#222222")

ax1.set_yticks(yp)
ax1.set_yticklabels(lopo["province"], fontsize=8.5)
ax1.set_xlim(0.42, 1.80)
ax1.set_xlabel("Leave-One-Province-Out Observed / Expected (O/E) Ratio")
ax1.grid(axis="x", ls=":", alpha=0.45)
ax1.legend(handles=[
    mpatches.Patch(color=TEAL, label="Metropolitan City (Mean O/E = 1.17)"),
    mpatches.Patch(color=CORAL, label="Non-Metro Province (Mean O/E = 0.91)"),
], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=8.1)
ax1.set_title("A. 17-Province Spatial LOPO Calibration Gap", loc="left", pad=10)

fair_order = [
    ("Sex", "Male"), ("Sex", "Female"),
    ("Age Band", "<50"), ("Age Band", "50-64"), ("Age Band", "65-74"), ("Age Band", "75-84"), ("Age Band", ">=85"),
    ("Arrest Location", "Public Place"), ("Arrest Location", "Private Home"),
    ("Geography", "Metropolitan"), ("Geography", "Non-Metro Province"),
    ("Bystander CPR", "Bystander CPR"), ("Bystander CPR", "No Bystander CPR"),
]
f_rows = [fair[(fair["axis"] == ax_name) & (fair["subgroup"] == sg)].iloc[0] for ax_name, sg in fair_order]
fdf = pd.DataFrame(f_rows).reset_index(drop=True)
yf = np.arange(len(fdf))[::-1]

axis_colors = {
    "Sex": NAVY,
    "Age Band": CORAL,
    "Arrest Location": TEAL,
    "Geography": AMBER,
    "Bystander CPR": SLATE,
}
b_cols = [axis_colors[a] for a in fdf["axis"]]
ax2.barh(yf, fdf["tpr"] * 100.0, height=0.62, color=b_cols, alpha=0.88)
for i, r in fdf.iterrows():
    val = r["tpr"] * 100.0
    lbl = f"{val:.1f}%  (AUC {r['auroc']:.2f}, O/E {r['oe_ratio']:.2f})"
    ax2.text(val + 1.5, yf[i], lbl, va="center", ha="left", fontsize=7.7, color="#222222")

for sep in [1.5, 3.5, 5.5, 10.5]:
    ax2.axhline(sep, color="#CCCCCC", lw=0.8, ls=":")

ax2.set_yticks(yf)
ax2.set_yticklabels([f"{r['subgroup']}" for _, r in fdf.iterrows()], fontsize=8.3)
ax2.set_xlim(0, 144)
ax2.set_xlabel("Sensitivity / True Positive Rate at p ≥ 5% Threshold (%)")
ax2.grid(axis="x", ls=":", alpha=0.45)
ax2.legend(handles=[mpatches.Patch(color=c, label=k) for k, c in axis_colors.items()],
           loc="upper center", bbox_to_anchor=(0.48, -0.12), fontsize=8.0, ncol=3)
ax2.set_title("B. Subgroup Algorithmic Fairness (2022–2024 Holdout)", loc="left", pad=10)

save_fig(fig, "Figure4_Spatial_LOPO_17Provinces_AlgorithmicFairness")
print("EYE-QC V2 COMPLETE.")
