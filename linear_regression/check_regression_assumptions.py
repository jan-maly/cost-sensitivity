import os
import numpy as np
from pabutools.election import parse_pabulib
from scipy import stats
import matplotlib.pyplot as plt
import statsmodels.api as sm

# -----------------------------------------------------
# INPUT AND OUTPUT FOLDERS
# -----------------------------------------------------

folder = "./linear_regression/data"
files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".pb")]

diagnostic_folder = os.path.join(folder, "diagnostic_plots")
os.makedirs(diagnostic_folder, exist_ok=True)

valid_instances = []   # instances for which all assumptions hold


# -----------------------------------------------------
# CREATE RESIDUAL + QQ PLOTS FOR EACH INSTANCE
# -----------------------------------------------------

for file in files:
    try:
        instance, profile = parse_pabulib(file)
    except Exception:
        continue

    # Extract values
    budget = float(instance.budget_limit)
    voters = float(instance.meta["num_votes"])

    proj_meta = instance.project_meta
    project_ids = list(proj_meta.keys())

    raw_costs = np.array([float(proj_meta[p]["cost"]) for p in project_ids])
    raw_votes = np.array([float(proj_meta[p]["votes"]) for p in project_ids])

    if len(raw_costs) < 3:
        continue

    # ---------------------------
    # Normalize
    # ---------------------------
    x = raw_costs / budget
    y = raw_votes / voters

    # Regression
    slope, intercept, r_value, p_value, stderr = stats.linregress(x, y)
    y_hat = slope * x + intercept
    residuals = y - y_hat

    fname = os.path.splitext(os.path.basename(file))[0]

    # # -----------------------------------------------------
    # # (1) RESIDUAL PLOT
    # # -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(x, residuals, alpha=0.7)
    ax.axhline(0, color="black", linewidth=1)

    ax.set_xlabel("Normalized cost")
    ax.set_ylabel("Residuals")
    ax.set_title(f"Residual plot for {fname}\nSlope={slope:.4f}, R²={r_value**2:.4f}")

    plt.tight_layout()
    plt.savefig(os.path.join(diagnostic_folder, f"{fname}_residuals.png"))
    plt.close(fig)

    # # -----------------------------------------------------
    # # (2) QQ-PLOT OF RESIDUALS
    # # -----------------------------------------------------
    fig = plt.figure(figsize=(7, 7))
    sm.qqplot(residuals, line='45', fit=True)
    plt.title(f"QQ-Plot of residuals for {fname}")

    plt.tight_layout()
    plt.savefig(os.path.join(diagnostic_folder, f"{fname}_qqplot.png"))
    plt.close(fig)


print(f"Residual and QQ plots saved to: {diagnostic_folder}")
