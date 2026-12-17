from collections.abc import Iterable, Callable, Collection
from copy import deepcopy, copy
import random

import numpy as np
from pabutools.election import Project, Instance, AbstractProfile, GroupSatisfactionMeasure, SatisfactionMeasure, \
    AbstractApprovalProfile, Cost_Sat, Cardinality_Sat, ApprovalProfile, ApprovalBallot, total_cost
from pabutools.fractions import frac
from pabutools.rules import BudgetAllocation
from pabutools.rules.mes.mes_rule import MESVoter, MESProject
from pabutools.rules.phragmen import PhragmenVoter
from pabutools.tiebreaking import TieBreakingRule, lexico_tie_breaking
from pabutools.utils import Numeric

from math import inf, ceil

import logging

from expe_code_acceptance_windows.settings import FIX_APP_SCORE_STRATEGY, FIX_APP_SCORE_BALLOT_ORDER, \
    FIX_APP_SCORE_RANDOM, FIX_APP_SCORE_NONE, CONSTANT_WORTHINESS_FACTOR

logger = logging.getLogger(__name__)


# Modified classes to account for the phantom mechanism.
# ModifiedBudgetAllocation stores the selected phantom projects in phantom_accept
# ModifiedProject stores extra data useful for phantom projects
class ModifiedBudgetAllocation(BudgetAllocation):
    def __init__(self, init=()):
        super().__init__(init)
        self.phantom_accept = list()

class ModifiedProject(Project):
    def __init__(self, name: str = "", cost: Numeric = 0, is_phantom=False, categories=None, targets=None, og_project=None, old_num_app=None, new_num_app=None, iteration_index=None):
        super().__init__(name, cost=cost, categories=categories, targets=targets)
        self.is_phantom = is_phantom
        self.og_project = og_project
        self.old_num_app = old_num_app
        self.new_num_app = new_num_app
        self.iteration_index = iteration_index



def phantom_ballot_order_fix_approval_score_strategy(new_project, new_num_approvals, project_approvers, project_non_approvers) -> None:
    """Strategy to fix the number of approvers in a profile. We follow here the order of the profile. Priority
    is given to the ballots who approved of the original project.
    Note that new_project initially appears in no ballot. """
    if len(project_approvers) >= new_num_approvals:
        for ballot in project_approvers[-new_num_approvals:]:
            ballot.add(new_project)
    else:
        for ballot in project_approvers:
            ballot.add(new_project)
        for ballot in project_non_approvers[:new_num_approvals - len(project_approvers)]:
            ballot.add(new_project)

def phantom_random_fix_approval_score_strategy(new_project, new_num_approvals, project_approvers, project_non_approvers) -> None:
    """Strategy to fix the number of approvers in a profile. We select a suitable number of ballots at random. Priority
    is given to the ballots who approved of the original project.
    Note that new_project initially appears in no ballot. """
    if len(project_approvers) > new_num_approvals:
        for ballot in random.sample(project_approvers, new_num_approvals):
            ballot.add(new_project)
    elif len(project_approvers) == new_num_approvals:
        for ballot in project_approvers:
            ballot.add(new_project)
    else:
        for ballot in project_approvers:
            ballot.add(new_project)
        for ballot in random.sample(project_non_approvers, new_num_approvals - len(project_approvers)):
            ballot.add(new_project)

def phantom_null_fix_approval_score_strategy(new_project, project_approvers) -> None:
    """Replicates the old profile. Does not change the number of approvals."""
    for ballot in project_approvers:
        ballot.add(new_project)

def add_phantom_projects(instance, profile, project, max_num_sub_projects):
    """Add the phantom projects corresponding to 'project' to a given instance and profile. At most 'max_num_sub_projects'
    phantom projects are added."""
    # Set up the instance with ModifiedProject, except for the ones corresponding to 'project'
    new_instance = Instance(budget_limit=instance.budget_limit)
    new_non_modified_projects = dict()
    for p in instance:
        if p != project:
            new_project = ModifiedProject(p.name, cost=p.cost, is_phantom=False, categories=p.categories, targets=p.targets, og_project=p)
            new_instance.add(new_project)
            new_non_modified_projects[p.name] = new_project

    # Replicate the profile, filling in the ModifiedProject, not for 'project'
    new_profile = ApprovalProfile(instance=new_instance)
    project_approvers = []
    project_non_approvers = []
    for b in profile:
        new_ballot = ApprovalBallot([new_non_modified_projects[p.name] for p in b if p != project])
        new_profile.append(new_ballot)
        if project in b:
            project_approvers.append(new_ballot)
        else:
            project_non_approvers.append(new_ballot)

    phantom_projects = []

    # Fixed values
    num_voters = new_profile.num_ballots()
    num_approvals = profile.approval_score(project)
    original_cost = project.cost

    # Compute the range of new number of approvals
    max_new_approvals = min(int((instance.budget_limit * num_approvals) // original_cost), num_voters)
    if max_new_approvals <= max_num_sub_projects:
        # selected_new_num_approvals = range(1, max_new_approvals + 1)
        # we changed this
        selected_new_num_approvals = range(ceil((1-CONSTANT_WORTHINESS_FACTOR)*num_approvals), max_new_approvals + 1)
    else:
        # selected_new_num_approvals = np.linspace(1, max_new_approvals, max_num_sub_projects, dtype=int)
        selected_new_num_approvals = np.linspace(ceil((1-CONSTANT_WORTHINESS_FACTOR)*num_approvals), max_new_approvals, max_num_sub_projects, dtype=int)

    # For each new number of approvals, create a dummy project and adjust the profile accordingly
    for iteration_index, new_num_approvals in enumerate(selected_new_num_approvals):
        # originally it was as in the following line, but we changed the definition:
        # new_cost = frac(original_cost * new_num_approvals, num_approvals) * CONSTANT_WORTHINESS_FACTOR
        new_cost = frac(original_cost * (new_num_approvals - (1 - CONSTANT_WORTHINESS_FACTOR) * num_approvals), (num_approvals * CONSTANT_WORTHINESS_FACTOR))
        new_project = ModifiedProject(f"{project.name}___{new_num_approvals}", cost=new_cost, is_phantom=True, categories=project.categories, targets=project.targets, og_project=project, old_num_app=len(project_approvers), new_num_app=new_num_approvals, iteration_index=iteration_index)
        new_instance.add(new_project)
        phantom_projects.append(new_project)

        if FIX_APP_SCORE_STRATEGY == FIX_APP_SCORE_BALLOT_ORDER:
            phantom_ballot_order_fix_approval_score_strategy(new_project, new_num_approvals, project_approvers, project_non_approvers)
        elif FIX_APP_SCORE_STRATEGY == FIX_APP_SCORE_RANDOM:
            phantom_random_fix_approval_score_strategy(new_project, new_num_approvals, project_approvers,
                                                             project_non_approvers)
        elif FIX_APP_SCORE_STRATEGY == FIX_APP_SCORE_NONE:
            phantom_null_fix_approval_score_strategy(new_project, project_approvers)
        else:
            raise ValueError(f"FIX_APP_SCORE_STRATEGY={FIX_APP_SCORE_STRATEGY} is not valid. Check settings.py for more details.")


    return new_instance, new_profile, phantom_projects

# ==============================================
#    MODIFICATION OF MES FOR PHANTOM PROJECTS
# ==============================================

def modified_mes_inner_algo(
    instance: Instance,
    profile: AbstractProfile,
    voters: list[MESVoter],
    projects: set[MESProject],
    tie_breaking_rule: TieBreakingRule,
    current_alloc: BudgetAllocation,
    all_allocs: list[BudgetAllocation],
) -> None:
    # print(f"Starting with {projects}, alloc is {current_alloc}")
    tied_projects: list[MESProject] = []
    best_afford = float("inf")
    for project in sorted(projects, key=lambda p: p.affordability):
        available_budget = sum(
            voters[i].total_budget() for i in project.supporter_indices
        )
        # print(f"Project {project.name}: {float(available_budget)} available")
        if available_budget < project.cost:  # unaffordable, can delete
            # print(f"Project {project.name} is not affordable, only {float(available_budget)} left for a cost of {float(project.cost)}")
            projects.remove(project)
            continue
        if (
            project.affordability > best_afford
        ):  # best possible afford for this round isn't good enough
            break
        project.supporter_indices.sort(
            key=lambda i: voters[i].budget_over_sat_project(project)
        )
        current_contribution = 0
        denominator = project.total_sat
        for i in project.supporter_indices:
            supporter = voters[i]
            afford_factor = frac(project.cost - current_contribution, denominator)
            if afford_factor * project.supporters_sat(supporter) <= supporter.budget:
                # found the best afford_factor for this project
                project.affordability = afford_factor
                if afford_factor < best_afford:
                    best_afford = afford_factor
                    tied_projects = [project]
                elif afford_factor == best_afford:
                    tied_projects.append(project)
                break
            current_contribution += supporter.total_budget()
            denominator -= supporter.multiplicity * project.supporters_sat(supporter)
    # print("Affordability:")
    # for p in sorted(projects, key=lambda p: p.affordability):
    #     print("\t", p.name, float(p.affordability))
    # print("Tied Projects:", tied_projects)
    if not tied_projects:
        all_allocs.append(current_alloc)
    else:
        remaining_tied_projects = []
        for project in tied_projects:
            # Weird below because it's MESProject and not Project directly
            if isinstance(project.project, ModifiedProject) and project.project.is_phantom:
                if total_cost(current_alloc) + project.cost <= instance.budget_limit:
                    current_alloc.phantom_accept.append(project.project)
                projects.remove(project)
            else:
                remaining_tied_projects.append(project)
        # print("Remaining Tied Projects:", remaining_tied_projects)
        if remaining_tied_projects:
            selected_project = tie_breaking_rule.untie(instance, profile, remaining_tied_projects)
            current_alloc.append(selected_project.project)
            projects.remove(selected_project)
            for i in selected_project.supporter_indices:
                supporter = voters[i]
                supporter.budget -= min(
                    supporter.budget,
                    best_afford * selected_project.supporters_sat(supporter),
                )
        modified_mes_inner_algo(
            instance,
            profile,
            voters,
            projects,
            tie_breaking_rule,
            current_alloc,
            all_allocs,
        )


def modified_method_of_equal_shares_scheme(
    instance: Instance,
    profile: AbstractProfile,
    sat_profile: GroupSatisfactionMeasure,
    initial_budget_per_voter: Numeric,
    initial_budget_allocation: BudgetAllocation,
    tie_breaking: TieBreakingRule,
    voter_budget_increment=None,
    binary_sat=False,
) -> BudgetAllocation | list[BudgetAllocation]:
    voters = []
    for index, sat in enumerate(sat_profile):
        voters.append(
            MESVoter(
                index,
                sat.ballot,
                sat,
                initial_budget_per_voter,
                sat_profile.multiplicity(sat),
            )
        )
        index += 1

    projects = set()
    for p in instance.difference(set(initial_budget_allocation)):
        mes_p = MESProject(p)
        total_sat = 0
        for i, v in enumerate(voters):
            indiv_sat = v.sat.sat_project(p)
            if indiv_sat > 0:
                total_sat += v.total_sat_project(p)
                mes_p.supporter_indices.append(i)
                if binary_sat:
                    mes_p.unique_sat_supporter = indiv_sat
                else:
                    mes_p.sat_supporter_map[v] = indiv_sat
        if total_sat > 0:
            if p.cost > 0:
                mes_p.total_sat = total_sat
                afford = frac(p.cost, total_sat)
                mes_p.initial_affordability = afford
                mes_p.affordability = afford
                projects.add(mes_p)
            else:
                initial_budget_allocation.append(p)

    budget_allocation = ModifiedBudgetAllocation(
        initial_budget_allocation
    )

    previous_outcome = budget_allocation

    while True:
        all_budget_allocations = []
        modified_mes_inner_algo(
            instance,
            profile,
            voters,
            copy(projects),
            tie_breaking,
            deepcopy(budget_allocation),
            all_budget_allocations,
        )
        outcome = all_budget_allocations[0]
        if voter_budget_increment is None:
            return outcome
        if not instance.is_feasible(outcome):
            return previous_outcome
        if instance.is_exhaustive(outcome, available_projects=projects):
            return outcome
        initial_budget_per_voter += voter_budget_increment
        previous_outcome = outcome
        for voter in voters:
            voter.budget = initial_budget_per_voter
        for p in projects:
            p.affordability = p.initial_affordability


def modified_method_of_equal_shares(
    instance: Instance,
    profile: AbstractProfile,
    sat_class: type[SatisfactionMeasure] | None = None,
    initial_budget_allocation: Iterable[Project] | None = None,
    resoluteness=True,
) -> BudgetAllocation | list[BudgetAllocation]:
    # print("=" * 50)
    # for b, m in sorted(profile.as_multiprofile().items(), key=lambda item: item[0]):
    #     print(b, m)
    # print(instance)
    # print(f"Project app scores: {[(p, profile.approval_score(p)) for p in instance if (not isinstance(p, ModifiedProject)) or (not p.is_phantom)]}, phantom app scores: {[(p, profile.approval_score(p)) for p in instance if isinstance(p, ModifiedProject) and p.is_phantom]}")


    if not resoluteness:
        raise ValueError("modified_method_of_equal_shares can only be used with resolutenes=True")
    tie_breaking = lexico_tie_breaking

    if initial_budget_allocation is not None:
        budget_allocation = ModifiedBudgetAllocation(initial_budget_allocation)
    else:
        budget_allocation = ModifiedBudgetAllocation()

    sat_profile = profile.as_sat_profile(sat_class=sat_class)

    if profile.num_ballots() == 0:
        return budget_allocation

    binary_sat = isinstance(profile, AbstractApprovalProfile)

    return modified_method_of_equal_shares_scheme(
        instance,
        profile,
        sat_profile,
        frac(instance.budget_limit, profile.num_ballots()),
        budget_allocation,
        tie_breaking,
        binary_sat=binary_sat,
    )


def modified_exhaustion_by_budget_increase(
    instance: Instance,
    profile: AbstractProfile,
    rule: Callable,
    rule_params: dict | None = None,
    initial_budget_allocation: Iterable[Project] | None = None,
    resoluteness: bool = True,
    exhaustive_stop: bool = True,
    budget_step: Numeric | None = None,
    budget_bound: Numeric | None = None,
) -> BudgetAllocation | list[BudgetAllocation]:
    if rule_params is None:
        rule_params = {}
    current_instance = deepcopy(instance)
    if initial_budget_allocation is None:
        initial_budget_allocation = BudgetAllocation()
    else:
        initial_budget_allocation = BudgetAllocation(initial_budget_allocation)
    rule_params["initial_budget_allocation"] = initial_budget_allocation
    if resoluteness:
        previous_outcome = copy(initial_budget_allocation)
    else:
        raise ValueError("Modified budget increase can only be used with resoluteness=True")
    if budget_step is None:
        budget_step = instance.budget_limit * frac(1, 100)
    if budget_bound is None:
        budget_bound = instance.budget_limit * (profile.num_ballots() + 1)
    rule_params["resoluteness"] = resoluteness
    non_phantom_projects = [p for p in instance if (not isinstance(p, ModifiedProject)) or (not p.is_phantom)]
    while current_instance.budget_limit <= budget_bound:
        outcome = rule(current_instance, profile, **rule_params)
        if not instance.is_feasible(outcome):
            return previous_outcome
        if exhaustive_stop and instance.is_exhaustive(outcome, available_projects=non_phantom_projects):
            return outcome
        current_instance.budget_limit += budget_step
        previous_outcome = outcome
    return previous_outcome

def modified_mes_add1(instance, profile, sat_class):
    return modified_exhaustion_by_budget_increase(
        instance,
        profile,
        modified_method_of_equal_shares,
        {"sat_class": sat_class},
        budget_step=instance.budget_limit * frac(1, 100),  # Important for runtime, default is 1
    )

def modified_mes_add1_cost(instance, profile):
    return modified_mes_add1(instance, profile, Cost_Sat)

def modified_mes_add1_card(instance, profile):
    return modified_mes_add1(instance, profile, Cardinality_Sat)

def modified_mes_cost(instance, profile):
    return modified_method_of_equal_shares(instance, profile, Cost_Sat)

def modified_mes_card(instance, profile):
    return modified_method_of_equal_shares(instance, profile, Cardinality_Sat)

# =================================================
#    MODIFICATION OF GREEDY FOR PHANTOM PROJECTS
# =================================================

def modified_greedy_utilitarian_scheme_additive(
    instance: Instance,
    profile: AbstractProfile,
    sat_profile: GroupSatisfactionMeasure,
    budget_allocation: BudgetAllocation,
    tie_breaking: TieBreakingRule,
) -> BudgetAllocation | list[BudgetAllocation]:

    projects = sorted(instance)
    for project in budget_allocation:
        projects.remove(project)
    projects = tie_breaking.order(instance, profile, projects)

    def satisfaction_density(proj):
        total_sat = sat_profile.total_satisfaction_project(proj)
        if total_sat > 0:
            if proj.cost > 0:
                return frac(total_sat, proj.cost)
            return inf
        return 0

    selection = ModifiedBudgetAllocation(
        budget_allocation
    )

    # We sort based on a tuple to ensure ties are broken as intended
    ordered_projects = sorted(
        projects, key=lambda p: (-satisfaction_density(p), projects.index(p))
    )

    remaining_budget = instance.budget_limit - total_cost(budget_allocation)
    for project in ordered_projects:
        if project.cost <= remaining_budget:
            if isinstance(project, ModifiedProject) and project.is_phantom:
                selection.phantom_accept.append(project)
            else:
                selection.append(project)
                remaining_budget -= project.cost

    return selection


def modified_greedy_utilitarian_welfare(
    instance: Instance,
    profile: AbstractProfile,
    sat_class: type[SatisfactionMeasure] | None = None,
    resoluteness: bool = True,
    initial_budget_allocation: Collection[Project] | None = None,
) -> BudgetAllocation | list[BudgetAllocation]:

    tie_breaking = lexico_tie_breaking

    if initial_budget_allocation is not None:
        budget_allocation = ModifiedBudgetAllocation(initial_budget_allocation)
    else:
        budget_allocation = ModifiedBudgetAllocation()

    sat_profile = profile.as_sat_profile(sat_class)

    return modified_greedy_utilitarian_scheme_additive(
        instance,
        profile,
        sat_profile,
        budget_allocation,
        tie_breaking,
    )

def modified_greed_cost(instance, profile):
    return modified_greedy_utilitarian_welfare(instance, profile, sat_class=Cost_Sat)

def modified_greed_card(instance, profile):
    return modified_greedy_utilitarian_welfare(instance, profile, sat_class=Cardinality_Sat)

# ===================================================
#    MODIFICATION OF PHRAGMEN FOR PHANTOM PROJECTS
# ===================================================

def modified_sequential_phragmen(
    instance: Instance,
    profile: AbstractApprovalProfile,
    initial_budget_allocation: Collection[Project] | None = None,
) -> BudgetAllocation | list[BudgetAllocation]:
    # print("=" * 50)
    # for b, m in sorted(profile.as_multiprofile().items(), key=lambda item: item[0]):
    #     print(b, m)
    # print(instance)
    # print(f"Project app scores: {[(p, profile.approval_score(p)) for p in instance if (not isinstance(p, ModifiedProject)) or (not p.is_phantom)]}, phantom app scores: {[(p, profile.approval_score(p)) for p in instance if isinstance(p, ModifiedProject) and p.is_phantom]}")
    def aux(
        projects,
        voters,
        alloc,
        cost,
        allocs,
    ):
        # print(f"\tStarting with remaining {projects} and alloc {alloc}")
        if len(projects) == 0:
            alloc.sort()
            if alloc not in allocs:
                allocs.append(alloc)
        else:
            min_new_maxload = None
            arg_min_new_maxload = None
            for project in projects:
                if approval_scores[project] == 0:
                    new_maxload = float("inf")
                else:
                    new_maxload = frac(
                        sum(voters[i].total_load() for i in supporters[project])
                        + project.cost,
                        approval_scores[project],
                    )
                # print(f"\t\t\t{project}: new ml = {new_maxload} ({float(new_maxload)})")
                if min_new_maxload is None or new_maxload < min_new_maxload:
                    min_new_maxload = new_maxload
                    arg_min_new_maxload = [project]
                elif min_new_maxload == new_maxload:
                    arg_min_new_maxload.append(project)

            # print(f"\t\t Tied projects: {arg_min_new_maxload}")

            # Stop if any of the potential projects cost too much
            if any(
                cost + project.cost > instance.budget_limit
                for project in arg_min_new_maxload
                if (not isinstance(project, ModifiedProject)) or (not project.is_phantom)
            ):
                # print(f"\t\tQuick stop because in {arg_min_new_maxload} project {[p for p in arg_min_new_maxload if cost + p.cost > instance.budget_limit]} would lead to too much")
                alloc.sort()
                if alloc not in allocs:
                    allocs.append(alloc)
            else:
                remaining_tied_projects = []
                for project in arg_min_new_maxload:
                    if isinstance(project, ModifiedProject) and project.is_phantom:
                        # Important to check for cost here because the previous check is disabled for phantom projects
                        if cost + project.cost <= instance.budget_limit:
                            alloc.phantom_accept.append(project)
                        projects.remove(project)
                    else:
                        remaining_tied_projects.append(project)
                # print(f"\t\t Remaining tied projects: {remaining_tied_projects}")
                if remaining_tied_projects:
                    selected_project = tie_breaking.untie(instance, profile, remaining_tied_projects)
                    for voter in voters:
                        if selected_project in voter.ballot:
                            voter.load = min_new_maxload
                    alloc.append(selected_project)
                    projects.remove(selected_project)
                    cost += selected_project.cost
                aux(
                    projects,
                    voters,
                    alloc,
                    cost,
                    allocs,
                )


    if not isinstance(profile, AbstractApprovalProfile):
        raise ValueError("The Sequential Phragmen Rule only applies to approval profiles.")

    tie_breaking = lexico_tie_breaking

    if initial_budget_allocation is None:
        initial_budget_allocation = ModifiedBudgetAllocation()
    else:
        initial_budget_allocation = ModifiedBudgetAllocation(initial_budget_allocation)
    current_cost = total_cost(initial_budget_allocation)

    initial_projects = set(
        p
        for p in instance
        if p not in initial_budget_allocation and p.cost <= instance.budget_limit
    )

    voters_details = [PhragmenVoter(b, 0, profile.multiplicity(b)) for b in profile]

    supporters = {
        proj: [i for i, v in enumerate(voters_details) if proj in v.ballot]
        for proj in initial_projects
    }

    approval_scores = {project: profile.approval_score(project) for project in instance}

    all_budget_allocations: list[BudgetAllocation] = []
    aux(
        initial_projects,
        voters_details,
        initial_budget_allocation,
        current_cost,
        all_budget_allocations,
    )

    return all_budget_allocations[0]
