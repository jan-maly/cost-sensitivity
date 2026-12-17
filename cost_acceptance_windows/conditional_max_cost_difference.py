import pandas as pd
from fractions import Fraction

# =====================================================
# FILE PATHS
# =====================================================
BUDGET_CSV = "acceptance_windows_analysis_phantom_poland_fixed_worthiness_random.csv"
INTERVALS_CSV = "csv_output/feasibility_intervals_poland_fixed.csv"
DOMINANCE_CSV = "csv_output/interval_dominance_poland_fixed.csv"
OUT_CSV = "csv_output/conditional_dominance_difference_poland_fixed.csv"

# =====================================================
# HELPERS
# =====================================================
def to_float(x):
    """Safely convert interval endpoints to float"""
    if pd.isna(x):
        return 0.0
    return float(Fraction(str(x)))

# =====================================================
# LOAD BUDGET PER INSTANCE
# =====================================================
budget_df = pd.read_csv(BUDGET_CSV, sep=";")

instance_budget = (
    budget_df[["instance", "budget_limit"]]
    .drop_duplicates()
    .set_index("instance")["budget_limit"]
    .to_dict()
)

# =====================================================
# LOAD INTERVALS AND EXTRACT MAX COST PER (instance, project, rule)
# =====================================================
intervals_df = pd.read_csv(INTERVALS_CSV)

intervals_df["interval_end"] = intervals_df["interval_end"].apply(to_float)

max_cost = (
    intervals_df
    .groupby(["instance", "project", "rule"])["interval_end"]
    .max()
    .to_dict()
)

# =====================================================
# LOAD DOMINANCE INFORMATION
# =====================================================
dom_df = pd.read_csv(DOMINANCE_CSV)

# =====================================================
# RULE PAIRS WE CARE ABOUT
# =====================================================
CARD_PAIR = ("modified_greed_card", "modified_mes_card")
COST_PAIR = ("modified_greed_cost", "modified_mes_cost")

# =====================================================
# AGGREGATE METRICS PER INSTANCE
# =====================================================
rows = []

for instance, inst_df in dom_df.groupby("instance"):
    budget = instance_budget.get(instance, None)
    if budget is None or budget == 0:
        continue  # safety

    # --- accumulators ---
    card_mes_dom = []
    card_greed_dom = []
    cost_mes_dom = []
    cost_greed_dom = []

    for _, r in inst_df.iterrows():
        project = r["project"]
        ra = r["rule_a"]
        rb = r["rule_b"]

        # =================================================
        # CARD RULES
        # =================================================
        if {ra, rb} == set(CARD_PAIR):
            greed = "modified_greed_card"
            mes = "modified_mes_card"

            g_max = max_cost.get((instance, project, greed), 0.0)
            m_max = max_cost.get((instance, project, mes), 0.0)

            # MES dominated by Greed
            if rb == mes and r["B_dominated"]:
                card_mes_dom.append((g_max - m_max) / budget)

            # Greed dominated by MES
            if ra == greed and r["A_dominated"]:
                card_greed_dom.append((m_max - g_max) / budget)

        # =================================================
        # COST RULES
        # =================================================
        if {ra, rb} == set(COST_PAIR):
            greed = "modified_greed_cost"
            mes = "modified_mes_cost"

            g_max = max_cost.get((instance, project, greed), 0.0)
            m_max = max_cost.get((instance, project, mes), 0.0)

            # MES dominated by Greed
            if rb == mes and r["B_dominated"]:
                cost_mes_dom.append((g_max - m_max) / budget)

            # Greed dominated by MES
            if ra == greed and r["A_dominated"]:
                cost_greed_dom.append((m_max - g_max) / budget)

    # =====================================================
    # FINAL METRICS (AVERAGES)
    # =====================================================
    rows.append({
        "instance": instance,

        "card_mes_dominated_by_greed":
            sum(card_mes_dom) / len(card_mes_dom) if card_mes_dom else 0.0,

        "card_greed_dominated_by_mes":
            sum(card_greed_dom) / len(card_greed_dom) if card_greed_dom else 0.0,

        "cost_mes_dominated_by_greed":
            sum(cost_mes_dom) / len(cost_mes_dom) if cost_mes_dom else 0.0,

        "cost_greed_dominated_by_mes":
            sum(cost_greed_dom) / len(cost_greed_dom) if cost_greed_dom else 0.0,
    })

# =====================================================
# SAVE OUTPUT
# =====================================================
out_df = pd.DataFrame(rows)
out_df.to_csv(OUT_CSV, index=False)

print(f"Wrote {OUT_CSV}")
