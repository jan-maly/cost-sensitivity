import pandas as pd
import numpy as np
from scipy.stats import t

# =====================
# INPUT/OUTPUT
# =====================
INPUT_CSV = "csv_output/feasibility_loss_pairwise_differences_poland_alpha_052.csv"
OUTPUT_CSV = "results_poland/t_tests_results_feasibility_losses_poland_alpha_052.csv"

df = pd.read_csv(INPUT_CSV, sep=";")

# =====================
# METRICS
# =====================
# only one metric here: difference of normalized feasibility losses
metrics = ["diff_feasibility_losses_norm"]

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
        # SIGNED-MAGNITUDE APPROACH
        # =====================
        sign = np.sign(np.mean(raw_Y))  # preserve direction
        Y = np.abs(raw_Y)               # test magnitude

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
            "mean": reported_mean,       # signed mean
            "std": sigma,
            "SE": SE,
            "t_stat": t_stat,
            "p_value": p_value,
            "LCB_95": reported_LCB,      # signed lower confidence bound
            "reject_H0_5pct": LCB > 0,   # significance based on magnitude
            "note": note,
        })

# =====================
# SAVE OUTPUT
# =====================
out = pd.DataFrame(results)
out.to_csv(OUTPUT_CSV, sep=";", index=False)

print(f"Saved t-test results for feasibility losses to {OUTPUT_CSV}")
