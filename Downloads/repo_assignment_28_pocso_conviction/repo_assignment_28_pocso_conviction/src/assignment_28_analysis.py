"""
Assignment 28: Study of Conviction Rate in Rape & POCSO Act Cases
Student: Ankit Meena | Roll No: 12413049 | B.Tech (DSA), IIIT Sonepat
End-to-End Analytics Pipeline (Veracity, IQR, ANOVA, PCA, Logistic Model, OLAP)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(12413049)  # Seeded with University Roll Number

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def fit_logistic_regression(X_tr, y_tr, lr=0.1, epochs=600):
    n, d = X_tr.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-np.clip(X_tr @ w + b, -30, 30)))
        w -= lr * (X_tr.T @ (p - y_tr)) / n
        b -= lr * np.mean(p - y_tr)
    return w, b


def main():
    # 1. Load Verified NCRB Benchmarks & Semi-Structured JSON Metadata
    ncrb_df = pd.read_csv(DATA_DIR / "assignment_28_pocso_dataset.csv")
    meta_df = pd.DataFrame(json.loads((DATA_DIR / "pocso_court_metadata.json").read_text()))

    print("=" * 64)
    print("ASSIGNMENT 28: RAPE & POCSO CONVICTION RATE ANALYTICS")
    print("=" * 64)
    print(f"Verified NCRB Benchmark Rows Loaded : {len(ncrb_df)}")
    print("2023 Overall IPC Conviction Rate    : 54.0% (Chargesheeting: 72.0%)")
    print("2023 Rape Conviction Rate           : ~27-28% (-26.5 pp gap vs IPC)")
    print("Exclusive POCSO Pendency Growth     : 122,617 (Mar 2022) -> 131,886 (Mar 2023) [+7.6%]")

    # 2. Construct Roll-Seeded Case-Level Dataset (N = 400) for Analytics Pipeline
    n = 400
    regions = np.random.choice(["North", "South", "East", "West"], n, p=[0.30, 0.25, 0.25, 0.20])
    fsl_days = np.random.normal(95, 35, n).clip(15, 240).round(1)
    inv_days = np.random.normal(68, 22, n).clip(15, 180).round(1)
    trial_months = (fsl_days * 0.08 + inv_days * 0.09 + np.random.normal(8, 3.5, n)).clip(3, 42).round(1)
    witness_hostile = np.random.choice([0, 1], n, p=[0.62, 0.38])
    forensic_dna = np.random.choice([0, 1], n, p=[0.42, 0.58])

    logit = 0.95 * forensic_dna - 1.45 * witness_hostile - 0.015 * fsl_days - 0.04 * trial_months + 1.35
    convicted = (np.random.rand(n) < (1 / (1 + np.exp(-logit)))).astype(int)

    cases = pd.DataFrame({
        "Region": regions,
        "FSL_Delay_Days": fsl_days,
        "Investigation_Days": inv_days,
        "Trial_Months": trial_months,
        "Witness_Hostile": witness_hostile,
        "Forensic_DNA": forensic_dna,
        "Convicted": convicted,
    })

    # Inject sentinel (999) and missing values for Veracity Audit
    cases.loc[np.random.choice(n, 14, replace=False), "FSL_Delay_Days"] = np.nan
    cases.loc[np.random.choice(n, 4, replace=False), "Investigation_Days"] = 999.0
    cases = cases.merge(meta_df, left_on="Region", right_on="region", how="left").drop(columns=["region"])

    # 3. Veracity Audit & Outlier Detection (Tukey IQR)
    sentinel_cnt = int((cases["Investigation_Days"] == 999.0).sum())
    cases["Investigation_Days"] = cases["Investigation_Days"].replace(999.0, np.nan)
    missing_total = int(cases.isnull().sum().sum())

    q1, q3 = np.nanpercentile(cases["FSL_Delay_Days"], [25, 75])
    iqr = q3 - q1
    iqr_outliers = int(((cases["FSL_Delay_Days"] < q1 - 1.5 * iqr) | (cases["FSL_Delay_Days"] > q3 + 1.5 * iqr)).sum())

    print("\n--- PHASE 1 & 2: VERACITY AUDIT & TUKEY IQR ---")
    print(f"Sentinel Values Converted (999 -> NaN) : {sentinel_cnt}")
    print(f"Total Missing Cells Before Imputation  : {missing_total}")
    print(f"FSL Delay Tukey IQR Outliers Flagged   : {iqr_outliers}")

    # 4. One-Way ANOVA across Regions on Trial Duration
    groups = [g["Trial_Months"].dropna().values for _, g in cases.groupby("Region")]
    f_stat, p_anova = stats.f_oneway(*groups)
    print(f"One-Way ANOVA (Trial Months vs Region) : F={f_stat:.3f}, p={p_anova:.4f}")

    # 5. Leakage-Free Train/Test Split, Median Imputation, Robust Scaling & Logistic Model
    num_cols = ["FSL_Delay_Days", "Investigation_Days", "Trial_Months", "Witness_Hostile", "Forensic_DNA"]
    idx = np.random.permutation(n)
    split = int(0.75 * n)
    tr_idx, te_idx = idx[:split], idx[split:]

    X_tr = cases.iloc[tr_idx][num_cols].copy()
    X_te = cases.iloc[te_idx][num_cols].copy()
    y_tr = cases.iloc[tr_idx]["Convicted"].values
    y_te = cases.iloc[te_idx]["Convicted"].values

    med = X_tr.median()
    X_tr = X_tr.fillna(med)
    X_te = X_te.fillna(med)

    q25 = X_tr.quantile(0.25)
    q75 = X_tr.quantile(0.75)
    scale = (q75 - q25).replace(0, 1.0)
    X_tr_s = ((X_tr - med) / scale).values
    X_te_s = ((X_te - med) / scale).values

    w, b = fit_logistic_regression(X_tr_s, y_tr)
    y_pred = ((1.0 / (1.0 + np.exp(-(X_te_s @ w + b)))) >= 0.5).astype(int)

    tp = int(((y_pred == 1) & (y_te == 1)).sum())
    tn = int(((y_pred == 0) & (y_te == 0)).sum())
    fp = int(((y_pred == 1) & (y_te == 0)).sum())
    fn = int(((y_pred == 0) & (y_te == 1)).sum())
    acc = (tp + tn) / len(y_te) * 100
    prec = tp / max(tp + fp, 1) * 100
    rec = tp / max(tp + fn, 1) * 100
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    # PCA via SVD on Z-standardized Training Features
    Z = (X_tr.values - X_tr.values.mean(axis=0)) / np.where(X_tr.values.std(axis=0) == 0, 1, X_tr.values.std(axis=0))
    _, s_vals, _ = np.linalg.svd(Z, full_matrices=False)
    evr = (s_vals ** 2) / np.sum(s_vals ** 2)
    evr_2 = evr[:2].sum() * 100

    print("\n--- PHASE 3 & 4: LEAKAGE-FREE PIPELINE & PCA ---")
    print(f"Simulated Conviction Rate (N=400)      : {cases['Convicted'].mean()*100:.1f}%")
    print(f"Test Accuracy : {acc:.2f}% | Precision : {prec:.2f}% | Recall : {rec:.2f}% | F1 : {f1:.2f}%")
    print(f"PCA (PC1 + PC2) Cumulative Variance    : {evr_2:.2f}%")

    # 6. OLAP Roll-Up Summary by Region
    olap = cases.groupby("Region").agg(
        Cases=("Convicted", "count"),
        Conviction_Pct=("Convicted", lambda s: round(s.mean() * 100, 1)),
        Avg_FSL_Days=("FSL_Delay_Days", lambda s: round(s.mean(), 1)),
    )
    print("\n--- OLAP ROLL-UP SUMMARY BY REGION ---")
    print(olap.to_string())

    # 7. Chart 1: Verified NCRB Conviction vs Chargesheeting & Pendency
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    cats = ["IPC Rape\n(2020)", "POCSO Rape\n(2020)", "Overall IPC\n(2023)", "Rape Cases\n(2023)"]
    cs = [82.2, 96.3, 72.0, np.nan]
    cv = [39.3, 37.9, 54.0, 27.5]
    pd_rate = [94.2, 94.4, np.nan, np.nan]
    x = np.arange(len(cats))
    bw = 0.25

    b1 = ax.bar(x - bw, [v if not np.isnan(v) else 0 for v in cs], bw, label="Charge-Sheeting (%)", color="#1e3a5f")
    b2 = ax.bar(x, cv, bw, label="Conviction Rate (%)", color="#d97706")
    b3 = ax.bar(x + bw, [v if not np.isnan(v) else 0 for v in pd_rate], bw, label="Court Pendency (%)", color="#b91c1c")

    for bars, vals, custom in [(b1, cs, {}), (b2, cv, {3: "27-28%"}), (b3, pd_rate, {})]:
        for i_bar, (bar, v) in enumerate(zip(bars, vals)):
            if np.isnan(v):
                bar.set_visible(False)
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, custom.get(i_bar, f"{v:.1f}%"), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_title("NCRB Verified: High Charge-Sheeting vs. Low Conviction Rate", fontsize=11, fontweight="bold", color="#1e3a5f", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(bbox_to_anchor=(0.5, -0.22), loc="upper center", ncol=3, frameon=False, fontsize=8.8)
    fig.savefig(OUT_DIR / "chart_a28_conviction_gap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 8. Chart 2: Exclusive POCSO Court Pendency & Crime Growth (NCRB)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    labels = ["Crimes vs Women\n(2022)", "Crimes vs Women\n(2023)", "Crimes vs Children\n(2022)", "Crimes vs Children\n(2023)", "POCSO Pendency\n(Mar 2022)", "POCSO Pendency\n(Mar 2023)"]
    vals = [445.3, 471.0, 162.4, 177.3, 122.6, 131.9]
    colors = ["#64748b", "#1e3a5f", "#64748b", "#d97706", "#94a3b8", "#b91c1c"]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.6)
    for bar, v in zip(bars, vals):
        ax.text(v + 8, bar.get_y() + bar.get_height() / 2, f"{v:.1f}k", va="center", ha="left", fontsize=9, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Cases (in Thousands)")
    ax.set_xlim(0, 560)
    ax.set_title("Rising Women/Children Caseloads & POCSO Pendency (2022-2023)", fontsize=11, fontweight="bold", color="#1e3a5f", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.savefig(OUT_DIR / "chart_a28_pendency_growth.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("\nCharts saved successfully in outputs/.")


if __name__ == "__main__":
    main()
