import pandas as pd
from fractions import Fraction
from itertools import combinations


INPUT_CSV = "poland_new_alpha.csv"  
OUTPUT_CSV = "csv_output/feasibility_loss_metadata_poland_alpha_052.csv"
PAIRWISE_OUTPUT_CSV = "csv_output/feasibility_loss_pairwise_differences_poland_alpha_052.csv"

# =====================
# LOAD & PREP
# =====================
df = pd.read_csv(INPUT_CSV, sep=";")

# Convert cost safely
df["new_cost"] = df["new_cost"].apply(lambda x: float(Fraction(str(x))))

# Sort for decreasing-cost traversal
df = df.sort_values(
    ["instance", "rule", "project", "new_cost"],
    ascending=[True, True, True, False]
)

# =====================
# COUNT FEASIBILITY LOSSES
# =====================
def count_losses(group):
    sel = group["is_selected"].tolist()
    return sum(sel[i] and not sel[i + 1] for i in range(len(sel) - 1))

project_losses = (
    df.groupby(["instance", "rule", "project"], as_index=False)
      .apply(count_losses)
      .rename(columns={None: "feasibility_losses"})
)

# =====================
# AGGREGATE STATISTICS
# =====================
summary = (
    project_losses
    .groupby(["instance", "rule"])
    .agg(
        num_projects=("project", "nunique"),
        mean_losses=("feasibility_losses", "mean"),
        median_losses=("feasibility_losses", "median"),
        frac_projects_with_loss=(
            "feasibility_losses",
            lambda x: (x > 0).mean()
        )
    )
    .reset_index()
)

# =====================
# PAIRWISE RULE COMPARISONS (PER INSTANCE)
# =====================

pairwise_rows = []

for instance, inst_df in summary.groupby("instance"):
    rules = inst_df["rule"].unique()

    # number of projects is instance-level (same across rules)
    num_projects = inst_df["num_projects"].iloc[0]

    # map rule -> mean_losses
    mean_losses_by_rule = dict(
        zip(inst_df["rule"], inst_df["mean_losses"])
    )

    for rule_a, rule_b in combinations(rules, 2):
        diff_norm = (
            mean_losses_by_rule[rule_a]
            - mean_losses_by_rule[rule_b]
        ) / num_projects

        pairwise_rows.append({
            "instance": instance,
            "rule_a": rule_a,
            "rule_b": rule_b,
            "diff_feasibility_losses_norm": diff_norm,
            "num_projects": num_projects,
        })


# =====================
# SAVE
# =====================
summary.to_csv(OUTPUT_CSV, sep=";", index=False)

print(f"Saved feasibility-loss statistics to {OUTPUT_CSV}")

pairwise_df = pd.DataFrame(pairwise_rows)


pairwise_df.to_csv(PAIRWISE_OUTPUT_CSV, sep=";", index=False)

print(f"Saved pairwise feasibility-loss differences to {PAIRWISE_OUTPUT_CSV}")

