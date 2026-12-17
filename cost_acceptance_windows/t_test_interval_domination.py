import pandas as pd
import numpy as np
from scipy.stats import t

# =====================
# LOAD CSV
# =====================
df = pd.read_csv(
    "csv_output/interval_dominance_metadata_poland_alpha_052.csv",
    sep=";"
)

# =====================
# METRICS
# =====================
SIGNED_METRIC = "diff_count_A_minus_B_norm"
REVERSE_SIGNED_METRIC = "diff_count_B_minus_A_norm"

metrics = [
    SIGNED_METRIC,
    REVERSE_SIGNED_METRIC,
    "mean_A_dominated",
    "median_A_dominated",
    "frac_nonzero_A_dominated",
    "mean_B_dominated",
    "median_B_dominated",
    "frac_nonzero_B_dominated",
    "mean_incomparable",
    "median_incomparable",
    "frac_nonzero_incomparable",
]

# =====================
# TEST PARAMETERS
# =====================
alpha = 0.05
results = []

group_cols = ["rule_a", "rule_b"]

# =====================
# T-TESTS
# =====================
for (rule_a, rule_b), g in df.groupby(group_cols):
    for metric in metrics:

        raw_Y = g[metric].dropna().values
        N = len(raw_Y)

        if N < 2:
            results.append({
                "rule_a": rule_a,
                "rule_b": rule_b,
                "metric": metric,
                "N": N,
                "mean": np.nan,
                "std": np.nan,
                "SE": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "LCB_95": np.nan,
                "reject_H0_5pct": False,
                "note": "N < 2",
            })
            continue

        # =====================
        # HANDLE SIGNED METRIC
        # =====================
        #if metric == SIGNED_METRIC:
        #    sign = np.sign(np.mean(raw_Y))
        #    Y = np.abs(raw_Y)          # test magnitude
        #else:
        #    sign = 1.0
        #    Y = raw_Y

        Y = raw_Y
        sign = 1.0

        # =====================
        # SAMPLE STATISTICS
        # =====================
        u_hat = np.mean(Y)
        sigma = np.std(Y, ddof=1)

        if sigma == 0:
            t_stat = np.inf if u_hat > 0 else -np.inf
            p_value = 0.0 if u_hat > 0 else 1.0
            LCB = u_hat
            SE = 0.0
            note = "zero variance"
        else:
            SE = sigma / np.sqrt(N)
            t_stat = u_hat / SE
            p_value = 1 - t.cdf(t_stat, df=N - 1)
            t_crit = t.ppf(1 - alpha, df=N - 1)
            LCB = u_hat - t_crit * SE
            note = ""

        # =====================
        # APPLY SIGN TO REPORTED VALUES
        # =====================
        reported_mean = sign * u_hat
        reported_LCB = sign * LCB

        # =====================
        # SAVE RESULT
        # =====================
        results.append({
            "rule_a": rule_a,
            "rule_b": rule_b,
            "metric": metric,
            "N": N,
            "mean": reported_mean,     # SIGNED MEAN
            "std": sigma,
            "SE": SE,
            "t_stat": t_stat,
            "p_value": p_value,
            "LCB_95": reported_LCB,    # SIGNED LCB
            "reject_H0_5pct": LCB > 0, # significance for positive mean
            "note": note,
        })

# =====================
# SAVE OUTPUT
# =====================
out = pd.DataFrame(results)
out.to_csv(
    "results_poland/t_tests_results_interval_dominance_poland_alpha_052.csv",
    sep=";",
    index=False
)

print("Saved t_tests_results_interval_dominance.csv")
