"""
Assignment 30: Undertrial Detention & Prison Overcrowding in India
Student: Ankit Meena | Roll No: 12413049 | B.Tech (DSA), IIIT Sonepat
End-to-End Analytics Pipeline (Veracity, Chi-Square, Logistic Model, k-Means, OLAP)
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


def kmeans_numpy(X, k=3, iters=30):
    centers = X[np.random.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        for c in range(k):
            if np.any(labels == c):
                centers[c] = X[labels == c].mean(axis=0)
    return centers


def main():
    # 1. Load Verified NCRB PSI Dataset & Semi-Structured JSON Metadata
    psi_df = pd.read_csv(DATA_DIR / "assignment_30_prison_dataset.csv")
    meta_df = pd.DataFrame(json.loads((DATA_DIR / "prison_facility_metadata.json").read_text()))

    print("=" * 64)
    print("ASSIGNMENT 30: UNDERTRIAL DETENTION & PRISON OVERCROWDING")
    print("=" * 64)
    print(f"Verified NCRB PSI Years Loaded      : {psi_df['year'].tolist()}")
    print("2022 Sanctioned Capacity vs Inmates : 436,266 vs 573,220 (Bed Deficit: 136,954 | 131.4%)")
    print("Occupancy Trend (2022 -> 2024)      : 131.4% -> 120.8% -> 112.7%")
    print("Undertrial Share (2022 -> 2024)     : 75.8% -> 76.2% -> 72.6% (93.9% released on bail in 2023)")

    # 2. Construct Roll-Seeded Undertrial Case Dataset (N = 450)
    n = 450
    jail_types = np.random.choice(["Central_Jail", "District_Jail", "Sub_Jail"], n, p=[0.35, 0.45, 0.20])
    max_sentence_m = np.random.choice([24, 36, 60, 84, 120], n, p=[0.22, 0.28, 0.25, 0.15, 0.10]).astype(float)
    detained_m = np.random.uniform(1, 48, n).round(1)
    first_time = np.random.choice([0, 1], n, p=[0.30, 0.70])
    legal_aid = np.random.choice([0, 1], n, p=[0.48, 0.52])
    surety_able = np.random.choice([0, 1], n, p=[0.55, 0.45])

    sec479_eligible = ((first_time == 1) & (detained_m >= max_sentence_m / 3.0)).astype(int)
    bail_logit = 1.4 * surety_able + 0.9 * legal_aid + 1.1 * sec479_eligible - 0.03 * detained_m - 0.8
    bail_granted = (np.random.rand(n) < (1 / (1 + np.exp(-bail_logit)))).astype(int)

    inmates = pd.DataFrame({
        "Jail_Type": jail_types,
        "Max_Sentence_Months": max_sentence_m,
        "Detained_Months": detained_m,
        "First_Time_Offender": first_time,
        "Legal_Aid_Assigned": legal_aid,
        "Surety_Affordable": surety_able,
        "Sec479_BNSS_Eligible": sec479_eligible,
        "Bail_Granted": bail_granted,
    })

    # Inject sentinel (-99) and missing values for Veracity Audit
    inmates.loc[np.random.choice(n, 16, replace=False), "Detained_Months"] = np.nan
    inmates.loc[np.random.choice(n, 5, replace=False), "Detained_Months"] = -99.0
    inmates = inmates.merge(meta_df, left_on="Jail_Type", right_on="jail_type", how="left").drop(columns=["jail_type"])

    # 3. Veracity Audit & Chi-Square Redundancy Test
    sentinel_cnt = int((inmates["Detained_Months"] == -99.0).sum())
    inmates["Detained_Months"] = inmates["Detained_Months"].replace(-99.0, np.nan)
    missing_total = int(inmates.isnull().sum().sum())

    ct = pd.crosstab(inmates["Surety_Affordable"], inmates["Bail_Granted"])
    chi2, p_chi, _, _ = stats.chi2_contingency(ct)

    print("\n--- PHASE 1 & 2: VERACITY AUDIT & CHI-SQUARE TEST ---")
    print(f"Sentinel Values Converted (-99 -> NaN) : {sentinel_cnt}")
    print(f"Total Missing Cells Before Imputation  : {missing_total}")
    print(f"Chi-Square (Surety vs Bail Granted)    : chi2={chi2:.2f}, p={p_chi:.2e}")
    print(f"Section 479 BNSS Eligible Undertrials  : {sec479_eligible.sum()} / {n} ({sec479_eligible.mean()*100:.1f}%)")

    # 4. Leakage-Free Train/Test Split, Robust Scaling, Logistic Model & k-Means
    num_cols = ["Max_Sentence_Months", "Detained_Months", "First_Time_Offender", "Legal_Aid_Assigned", "Surety_Affordable", "Sec479_BNSS_Eligible"]
    idx = np.random.permutation(n)
    split = int(0.75 * n)
    tr_idx, te_idx = idx[:split], idx[split:]

    X_tr = inmates.iloc[tr_idx][num_cols].copy()
    X_te = inmates.iloc[te_idx][num_cols].copy()
    y_tr = inmates.iloc[tr_idx]["Bail_Granted"].values
    y_te = inmates.iloc[te_idx]["Bail_Granted"].values

    med = X_tr.median()
    X_tr = X_tr.fillna(med)
    X_te = X_te.fillna(med)

    scale = (X_tr.quantile(0.75) - X_tr.quantile(0.25)).replace(0, 1.0)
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

    km_data = inmates[["Detained_Months", "Max_Sentence_Months"]].fillna(inmates[["Detained_Months", "Max_Sentence_Months"]].median()).values
    centers = kmeans_numpy(km_data, k=3)

    print("\n--- PHASE 3 & 4: LEAKAGE-FREE PIPELINE & k-MEANS ---")
    print(f"Test Accuracy : {acc:.2f}% | Precision : {prec:.2f}% | Recall : {rec:.2f}% | F1 : {f1:.2f}%")
    print(f"k-Means (k=3) Cluster Centers (Months) : {np.round(centers, 1).tolist()}")

    # 5. OLAP Roll-Up Summary by Jail Type
    olap = inmates.groupby("Jail_Type").agg(
        Inmates=("Bail_Granted", "count"),
        Sec479_Eligible_Pct=("Sec479_BNSS_Eligible", lambda s: round(s.mean() * 100, 1)),
        Bail_Rate_Pct=("Bail_Granted", lambda s: round(s.mean() * 100, 1)),
    )
    print("\n--- OLAP ROLL-UP SUMMARY BY JAIL TYPE ---")
    print(olap.to_string())

    # 6. Chart 1: NCRB PSI Occupancy vs Undertrial Share (2022-2024)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    years = ["2022", "2023", "2024"]
    occ = [131.4, 120.8, 112.7]
    ut = [75.8, 76.2, 72.6]
    x = np.arange(len(years))
    bw = 0.32

    b1 = ax.bar(x - bw / 2, occ, bw, label="Occupancy Rate (%)", color="#b91c1c")
    b2 = ax.bar(x + bw / 2, ut, bw, label="Undertrial Share (%)", color="#1e3a5f")
    ax.axhline(100, color="#0f766e", linestyle="--", linewidth=1.3, label="Sanctioned Capacity (100%)")

    for bar, v in zip(b1, occ):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#b91c1c")
    for bar, v in zip(b2, ut):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1e3a5f")

    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 152)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_title("India Prison Occupancy vs. Undertrial Share (NCRB PSI 2022-2024)", fontsize=11, fontweight="bold", color="#1e3a5f", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(bbox_to_anchor=(0.5, -0.22), loc="upper center", ncol=3, frameon=False, fontsize=8.8)
    fig.savefig(OUT_DIR / "chart_a30_occupancy_trend.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 7. Chart 2: Capacity Deficit & Regional Disparity (NCRB PSI)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
    labels = ["Delhi Prisons\n(2023 Est.)", "India Avg\n(PSI 2022)", "India Avg\n(PSI 2023)", "India Avg\n(PSI 2024)", "Sanctioned\nCapacity", "Telangana\n(PSI 2023)"]
    vals = [200.0, 131.4, 120.8, 112.7, 100.0, 72.8]
    colors = ["#991b1b", "#b91c1c", "#d97706", "#f59e0b", "#0f766e", "#1e3a5f"]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.6)
    ax.axvline(100, color="#0f766e", linestyle="--", linewidth=1.1)
    for bar, v in zip(bars, vals):
        ax.text(v + 3, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=9, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Occupancy Rate (%)")
    ax.set_xlim(0, 232)
    ax.set_title("Prison Occupancy Benchmarks & State Disparity (NCRB PSI)", fontsize=11, fontweight="bold", color="#1e3a5f", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.savefig(OUT_DIR / "chart_a30_state_disparity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("\nCharts saved successfully in outputs/.")


if __name__ == "__main__":
    main()
