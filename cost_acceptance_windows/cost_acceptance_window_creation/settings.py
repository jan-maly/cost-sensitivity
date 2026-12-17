from gmpy2 import mpq

# Number of new approval score tested, i.e., number of dummy projects
NUM_NEW_APPROVAL_SCORES = 50

# Strategy to fix the number of approvers to a given value: in the order of appearance in the profile, or randomly selected
FIX_APP_SCORE_BALLOT_ORDER = "FIX_APP_SCORE_BALLOT_ORDER"
FIX_APP_SCORE_RANDOM = "FIX_APP_SCORE_RANDOM"
FIX_APP_SCORE_NONE = "FIX_APP_SCORE_NONE"  # The approval score is not changed, this is equivalent to discount monotonicity
FIX_APP_SCORE_STRATEGY = FIX_APP_SCORE_RANDOM  # Use here one of the constants from above

# The new cost c' of a project is c' = c*(N' - (CONSTANT_WORTHINESS_FACTOR) * N) / (N * CONSTANT_WORTHINESS_FACTOR),
# where c is the old cost, N is the old approval score and N' is the new approval score, 
# CONSTANT_WORTHINESS_FACTOR is defined below.
CONSTANT_WORTHINESS_FACTOR = mpq(52,100)