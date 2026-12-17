import pandas as pd
import numpy as np
from scipy.stats import t

# Load data
df = pd.read_csv("csv_output/conditional_dominance_difference_poland_discount.csv")
OUTPUT_CSV = "results_poland/t_tests_results_conditional_mean_poland_discount.csv"

Y_COLUMNS = [
    "card_mes_dominated_by_greed",
    "card_greed_dominated_by_mes",
    "cost_mes_dominated_by_greed",
    "cost_greed_dominated_by_mes",
]

ALPHA = 0.05

results = []

for col in Y_COLUMNS:
    Y = df[col].astype(float).to_numpy()
    N = len(Y)

    # Sample mean
    u_hat = Y.mean()

    # Sample standard deviation (N-1 in denominator)
    sigma = Y.std(ddof=1)

    # Standard error
    se = sigma / np.sqrt(N)

    # t statistic
    t_stat = u_hat / se if se > 0 else np.inf

    # One-sided p-value
    p_value = 1 - t.cdf(t_stat, df=N - 1)

    # One-sided lower confidence bound
    t_quantile = t.ppf(1 - ALPHA, df=N - 1)
    lcb = u_hat - t_quantile * se

    results.append({
        "measure": col,
        "N": N,
        "mean": u_hat,
        "std": sigma,
        "SE": se,
        "t_stat": t_stat,
        "p_value": p_value,
        "LCB_95": lcb,
        "reject_H0_mu_le_0": lcb > 0,
    })

# =====================
# SAVE RESULTS
# =====================
results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_CSV, index=False)

print(f"Saved t-test results to: {OUTPUT_CSV}")
