import pandas as pd

# =====================
# LOAD CSV
# =====================
df = pd.read_csv(
    "csv_output/interval_dominance_poland_alpha_052.csv"
)

# =====================
# ENSURE BOOLEAN → INT
# =====================
for col in ["A_dominated", "B_dominated", "incomparable"]:
    df[col] = df[col].astype(int)

# =====================
# GROUP BY INSTANCE AND RULE PAIRS
# =====================
grouped = df.groupby(["instance", "rule_a", "rule_b"])

summary_rows = []

for (instance, rule_a, rule_b), group in grouped:
    num_projects = len(group)

    count_A_dominated = group["A_dominated"].sum()
    count_B_dominated = group["B_dominated"].sum()

    summary_rows.append({
        "instance": instance,
        "rule_a": rule_a,
        "rule_b": rule_b,

        # ===== COUNTS =====
        # "count_A_dominated": count_A_dominated,
        # "count_B_dominated": count_B_dominated,
        "num_projects": num_projects,

        # ===== RAW DIFFERENCE =====
        # "diff_count_A_minus_B": count_A_dominated - count_B_dominated,

        # ===== EXPLICITLY NORMALIZED DIFFERENCE =====
        "diff_count_A_minus_B_norm": (
            (count_A_dominated - count_B_dominated) / num_projects
            if num_projects > 0 else 0
        ),

        "diff_count_B_minus_A_norm": (
                    (count_B_dominated - count_A_dominated) / num_projects
                    if num_projects > 0 else 0
                ),

        # ===== MEANS (fractions of projects) ===== 
        "mean_A_dominated": group["A_dominated"].mean(), 
        "mean_B_dominated": group["B_dominated"].mean(), 
        "mean_incomparable": group["incomparable"].mean(), 

        # ===== MEDIANS ===== 
        
        "median_A_dominated": group["A_dominated"].median(),
        "median_B_dominated": group["B_dominated"].median(), 
        "median_incomparable": group["incomparable"].median(), 
        
        # ===== FRACTION NON-ZERO ===== 
        
        "frac_nonzero_A_dominated": (group["A_dominated"] != 0).mean(), 
        "frac_nonzero_B_dominated": (group["B_dominated"] != 0).mean(), 
        "frac_nonzero_incomparable": (group["incomparable"] != 0).mean(),
    })



# =====================
# CREATE SUMMARY DATAFRAME
# =====================
summary_df = pd.DataFrame(summary_rows)

# =====================
# SAVE OUTPUT
# =====================
summary_df.to_csv(
    "csv_output/interval_dominance_metadata_poland_alpha_052.csv",
    index=False,
    sep=";"
)

print("Saved interval_dominance_metadata.csv")
