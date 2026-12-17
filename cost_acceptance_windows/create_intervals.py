import pandas as pd
from fractions import Fraction

# =====================
# LOAD DATA
# =====================
df = pd.read_csv(
    "acceptance_windows_analysis_phantom_poland_discount_mon.csv",
    sep=";"
)

df["new_cost"] = df["new_cost"].apply(lambda x: float(Fraction(str(x))))

# Exclude rows where new_cost is 0
df = df[df["new_cost"] != 0]

df = df.sort_values(
    ["instance", "rule", "project", "new_cost"]
)

interval_rows = []

for (instance, rule, project), g in df.groupby(
    ["instance", "rule", "project"]
):
    g = g.reset_index(drop=True)

    in_interval = False
    start = None

    for i, row in g.iterrows():
        selected = bool(row["is_selected"])
        cost = row["new_cost"]

        if selected and not in_interval:
            in_interval = True
            start = cost

        elif not selected and in_interval:
            end = g.loc[i - 1, "new_cost"]
            interval_rows.append({
                "instance": instance,
                "project": project,
                "rule": rule,
                "interval_start": start,
                "interval_end": end
            })
            in_interval = False

    if in_interval:
        interval_rows.append({
            "instance": instance,
            "project": project,
            "rule": rule,
            "interval_start": start,
            "interval_end": g.iloc[-1]["new_cost"]
        })

interval_df = pd.DataFrame(interval_rows)
interval_df.to_csv("csv_output/feasibility_intervals_poland_discount.csv", index=False)
