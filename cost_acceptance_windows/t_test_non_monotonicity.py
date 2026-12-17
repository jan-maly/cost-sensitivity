import pandas as pd
import numpy as np
from scipy.stats import t

# Load data
df = pd.read_csv("csv_output/feasibility_loss_metadata_poland_alpha_052.csv", sep=";")

metrics = {
    "mean_losses": "mean_losses",
    "median_losses": "median_losses",
    "frac_projects_with_loss": "frac_projects_with_loss",
}

alpha = 0.05
results = []

for rule, df_rule in df.groupby("rule"):
    for label, col in metrics.items():
        Y = df_rule[col].dropna().values
        N = len(Y)

        if N < 2:
            # t-test not defined
            results.append({
                "rule": rule,
                "metric": label,
                "N": N,
                "mean": np.nan,
                "std": np.nan,
                "SE": np.nan,
                "t_stat": np.nan,
                "p_value": np.nan,
                "LCB_95": np.nan,
                "note": "N < 2"
            })
            continue

        u_hat = np.mean(Y)
        sigma = np.std(Y, ddof=1)

        if sigma == 0:
            # Degenerate case: all observations identical
            t_stat = np.inf if u_hat > 0 else -np.inf
            p_value = 0.0 if u_hat > 0 else 1.0
            LCB = u_hat
            note = "zero variance"
        else:
            SE = sigma / np.sqrt(N)
            t_stat = u_hat / SE
            p_value = 1 - t.cdf(t_stat, df=N-1)
            t_crit = t.ppf(1 - alpha, df=N-1)
            LCB = u_hat - t_crit * SE
            note = ""

        results.append({
            "rule": rule,
            "metric": label,
            "N": N,
            "mean": u_hat,
            "std": sigma,
            "SE": sigma / np.sqrt(N) if sigma != 0 else 0.0,
            "t_stat": t_stat,
            "p_value": p_value,
            "LCB_95": LCB,
            "reject_H0_5pct": LCB > 0,
            "note": note
        })

results_df = pd.DataFrame(results)
results_df.to_csv("results_poland/t_test_results_non_monotonicity_poland_alpha_052.csv", sep=";", index=False)
