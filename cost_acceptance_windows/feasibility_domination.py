import pandas as pd
from fractions import Fraction
from itertools import combinations

# =====================================================
# CONSTANTS
# =====================================================
EPSILON = Fraction(1, 10**6)  # tiny shift to exclude endpoints

# =====================================================
# HELPERS
# =====================================================

def to_fraction(x):
    """Convert string or number to Fraction, missing or 0 -> 0"""
    if pd.isna(x) or x == 0:
        return Fraction(0)
    return Fraction(str(x))

def normalize_intervals(intervals):
    """Remove trivial intervals (0,0) and ensure l <= r"""
    clean = []
    for l, r in intervals:
        if l == 0 and r == 0:
            continue
        if l > r:
            raise ValueError(f"Invalid interval ({l},{r})")
        clean.append((l, r))
    return clean

def interval_difference_pairwise(i1, i2):
    """
    Exact set difference i1 \\ i2.
    Intervals are closed [l, r] with Fractions.
    Result never includes shared endpoints.
    """
    i1_start, i1_end = i1
    i2_start, i2_end = i2

    # no overlap
    if i2_end <= i1_start or i2_start >= i1_end:
        return [(i1_start, i1_end)]

    result = []

    # left remainder
    if i1_start < i2_start:
        result.append((i1_start, i2_start))

    # right remainder
    if i1_end > i2_end:
        result.append((i2_end, i1_end))

    return result


def sets_of_intervals_difference(A, B):
    """
    Compute exact set difference A \\ B.
    A, B are lists of (l, r) Fractions.
    """
    result = list(A)

    for iB in B:
        new_result = []
        for i in result:
            new_result.extend(interval_difference_pairwise(i, iB))
        result = new_result
        if not result:
            break

    return result


def interval_difference_eps(A, B, eps=EPSILON):
    """
    Return intervals in A that are NOT covered by any interval in B.
    Strict: excludes points equal to B intervals.
    """
    results = []
    for lA, rA in A:
        trimmed_subsets = [(lA, rA)]  # This is populated by truncating (lA, rA) into subsets
        for lB, rB in B:
            # For each of the remaining parts of A, we trim them w.r.t. B
            new_trimmed_subsets = []
            for llA, rrA in trimmed_subsets:
                if llA > rB or rrA < lB:
                    # if no overlap, the subset remains as was before
                    new_trimmed_subsets.append((llA, rrA))
                else:
                    # else, we trim the subset of A, potentially creating more subsets
                    if llA < lB:
                        new_trimmed_subsets.append((llA, lB))
                    if rrA > rB:
                        new_trimmed_subsets.append((rB, rrA))
            trimmed_subsets = new_trimmed_subsets
        results.extend(trimmed_subsets)
    return results

def is_subset(A, B):
    """Check if all intervals of A are covered by intervals in B"""
    for lA, rA in A:
        covered = False
        for lB, rB in B:
            if lB <= lA and rA <= rB:
                covered = True
                break
        if not covered:
            return False
    return True

# =====================================================
# LOAD INTERVAL CSV
# =====================================================

INPUT_CSV = "csv_output/feasibility_intervals_poland_discount.csv"
df = pd.read_csv(INPUT_CSV)

# convert intervals to fractions
df["l"] = df["interval_start"].apply(to_fraction)
df["r"] = df["interval_end"].apply(to_fraction)

# =====================================================
# DEFINE RULE PAIRS (ALL PAIRWISE RULE COMPARISONS)
# =====================================================

# collect all rules appearing in the CSV
all_rules = sorted(df["rule"].unique())

# all unordered rule pairs
rule_pairs = list(combinations(all_rules, 2))


# =====================================================
# GROUP INTERVALS BY INSTANCE, PROJECT, RULE
# =====================================================

intervals_by_key = {}
for key, g in df.groupby(["instance", "project", "rule"]):
    intervals_by_key[key] = normalize_intervals(list(zip(g["l"], g["r"])))

# =====================================================
# DOMINANCE COMPUTATION
# =====================================================

rows = []

for (instance, project), _ in df.groupby(["instance", "project"]):
    for rule_a, rule_b in rule_pairs:

        # --- STEP 0: get intervals (may be empty) ---
        A = intervals_by_key.get((instance, project, rule_a), [])
        B = intervals_by_key.get((instance, project, rule_b), [])

        # --- STEP 1: TRIVIAL DOMINATION ---
        if not A and B:
            rows.append({"instance": instance, "project": project,
                         "rule_a": rule_a, "rule_b": rule_b,
                         "A_dominated": True, "B_dominated": False, "incomparable": False})
            continue
        elif not B and A:
            rows.append({"instance": instance, "project": project,
                         "rule_a": rule_a, "rule_b": rule_b,
                         "A_dominated": False, "B_dominated": True, "incomparable": False})
            continue
        elif not A and not B:
            rows.append({"instance": instance, "project": project,
                         "rule_a": rule_a, "rule_b": rule_b,
                         "A_dominated": False, "B_dominated": False, "incomparable": True})
            continue

        # --- STEP 2: SUBSET CHECKS ---
        A_in_B = is_subset(A, B)
        B_in_A = is_subset(B, A)

        # --- STEP 3: EPSILON-SAFE DIFFERENCES ---
        A_minus_B = interval_difference_eps(A, B)
        B_minus_A = interval_difference_eps(B, A)

        # --- STEP 4: DOMINANCE FLAGS ---
        A_dominated = False
        B_dominated = False
        incomparable = False

        if A == B:
            incomparable = True
        else:
            # A ⊂ B → check if all points in B\A > all points in A
            if A_in_B and B_minus_A:
                min_Bextra = min(l for l, _ in B_minus_A)
                max_A = max(r for _, r in A)
                if min_Bextra >= max_A:
                    A_dominated = True


                # check if all points in A\B > all points in B
                max_Bextra = max(r for _, r in B_minus_A)
                min_A = min(l for l, _ in A)
                if max_Bextra <= min_A:
                    B_dominated = True

            # B ⊂ A → check if all points in A\B < all points in B
            if B_in_A and A_minus_B:
                max_Aextra = max(r for _, r in A_minus_B)
                min_B = min(l for l, _ in B)
                if max_Aextra <= min_B:
                    A_dominated = True

                min_Aextra = min(l for l, _ in A_minus_B)
                max_B = max(r for _, r in B)
                if min_Aextra >= max_B:
                    B_dominated = True

            # general case with gaps
            if not A_dominated and not B_dominated and A_minus_B and B_minus_A:
                if max(r for _, r in A_minus_B) <= min(l for l, _ in B_minus_A):
                    A_dominated = True
                if max(r for _, r in B_minus_A) <= min(l for l, _ in A_minus_B):
                    B_dominated = True

            if not A_dominated and not B_dominated:
                incomparable = True

        # --- STEP 5: SAVE ROW ---
        rows.append({
            "instance": instance,
            "project": project,
            "rule_a": rule_a,
            "rule_b": rule_b,
            "A_dominated": A_dominated,
            "B_dominated": B_dominated,
            "incomparable": incomparable
        })

# =====================================================
# SAVE CSV
# =====================================================

out_df = pd.DataFrame(rows)
out_df.to_csv("csv_output/interval_dominance_poland_discount.csv", index=False)
print("Wrote interval_dominance.csv")
