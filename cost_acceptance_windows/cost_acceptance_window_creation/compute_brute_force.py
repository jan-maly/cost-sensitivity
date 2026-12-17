import csv
import os
import random
import time
from collections.abc import Iterable
from copy import deepcopy
from multiprocessing import Pool

import numpy as np

from pabutools.election import ApprovalProfile, Project, parse_pabulib
from pabutools.fractions import frac
from pabutools.rules import sequential_phragmen

from expe_code.selected_projects_analysis import mes_add1_cost, mes_add1_card, greed_cost, greed_card, \
    remove_too_expensive_projects, mes_cost, mes_card, naive_mes_cost, naive_mes_card
from expe_code_acceptance_windows.settings import FIX_APP_SCORE_STRATEGY, FIX_APP_SCORE_BALLOT_ORDER, \
    FIX_APP_SCORE_RANDOM, NUM_NEW_APPROVAL_SCORES, FIX_APP_SCORE_NONE, CONSTANT_WORTHINESS_FACTOR


def quick_get_cardinality_params(instance_file_path: str) -> tuple[int, int]:
    with open(instance_file_path, 'r', encoding='utf-8') as f:
        num_projects = None
        num_voters = None
        for line in f:
            line = line.strip()
            if line.startswith('num_projects;'):
                try:
                    num_projects = int(line.split(';', 1)[1])
                except (IndexError, ValueError):
                    raise ValueError(f"Invalid num_projects line in {instance_file_path}: {line}")
            elif line.startswith('num_votes;'):
                try:
                    num_voters = int(line.split(';', 1)[1])
                except (IndexError, ValueError):
                    raise ValueError(f"Invalid num_votes line in {instance_file_path}: {line}")
            if num_projects is not None and num_voters is not None:
                return (num_projects, num_voters)
    raise ValueError(f"num_projects not found in {instance_file_path}")

def ballot_order_fix_approval_score_strategy(profile: ApprovalProfile, project: Project, app_set_size: int) -> ApprovalProfile:
    new_profile = deepcopy(profile)
    approvers = []
    non_approvers = []
    for b in new_profile:
        if project in b:
            approvers.append(b)
        else:
            non_approvers.append(b)
    if len(approvers) > app_set_size:
        for b in approvers[:len(approvers) - app_set_size]:
            b.remove(project)
        return new_profile
    elif len(approvers) < app_set_size:
        for b in non_approvers[:app_set_size - len(approvers)]:
            b.add(project)
        return new_profile
    return new_profile

def random_fix_approval_score_strategy(profile: ApprovalProfile, project: Project, app_set_size: int) -> ApprovalProfile:
    new_profile = deepcopy(profile)
    approvers = []
    non_approvers = []
    for b in new_profile:
        if project in b:
            approvers.append(b)
        else:
            non_approvers.append(b)
    if len(approvers) > app_set_size:
        # print("aaa", len(approvers), app_set_size, len(approvers), len(approvers) - app_set_size)
        new_disapprovers = random.sample(approvers, len(approvers) - app_set_size)
        for b in new_disapprovers:
            b.remove(project)
        return new_profile
    elif len(approvers) < app_set_size:
        # print("bbb", len(non_approvers), app_set_size, len(approvers), app_set_size - len(approvers))
        new_approvers = random.sample(non_approvers, app_set_size - len(approvers))
        for b in new_approvers:
            b.add(project)
        return new_profile
    else:
        return new_profile

def compute_acceptance_windows_for_project(args):
    random.seed(5864)

    instance_file_path, rule, project, was_accepted = args

    instance, profile = parse_pabulib(instance_file_path)
    assert isinstance(profile, ApprovalProfile)
    remove_too_expensive_projects(instance)

    num_approvals = profile.approval_score(project)
    original_cost = project.cost

    res = []
    max_new_approvals = min(int((instance.budget_limit * num_approvals) // original_cost), profile.num_ballots())
    num_iterations = NUM_NEW_APPROVAL_SCORES
    if max_new_approvals <= num_iterations:
        selected_new_num_approvals = range(1, max_new_approvals + 1)
    else:
        selected_new_num_approvals = np.linspace(1, max_new_approvals, num_iterations, dtype=int)

    print(
        f"\tFor {instance.file_name} and {rule.__name__}: starting with project {project}. {len(selected_new_num_approvals)} iterations planned.")

    for iteration_index, new_num_approvals in enumerate(selected_new_num_approvals):
        new_cost = frac(original_cost * new_num_approvals, num_approvals) * CONSTANT_WORTHINESS_FACTOR
        if FIX_APP_SCORE_STRATEGY == FIX_APP_SCORE_BALLOT_ORDER:
            new_profile = ballot_order_fix_approval_score_strategy(profile, project, new_num_approvals)
        elif FIX_APP_SCORE_STRATEGY == FIX_APP_SCORE_RANDOM:
            new_profile = random_fix_approval_score_strategy(profile, project, new_num_approvals)
        elif FIX_APP_SCORE_STRATEGY == FIX_APP_SCORE_NONE:
            new_profile = profile
        else:
            raise ValueError(f"FIX_APP_SCORE_STRATEGY={FIX_APP_SCORE_STRATEGY} is not valid. Check settings.py for more details.")
        # print(f"\t\t New profile computed: {new_profile}")
        instance.get_project(project).cost = new_cost
        new_budget_allocation = rule(instance, new_profile)
        instance.get_project(project).cost = original_cost
        # print("\t\t New budget allocation computed")

        res.append({
            'instance': instance.file_name,
            'budget_limit': instance.budget_limit,
            'num_ballots': profile.num_ballots(),
            'rule': rule.__name__,
            'project': project,
            'fix_app_score_strategy': FIX_APP_SCORE_STRATEGY,
            'constant_worth_factor': CONSTANT_WORTHINESS_FACTOR,
            'iteration': iteration_index,
            'num_approvals': num_approvals,
            'original_cost': original_cost,
            'new_num_approvals': new_num_approvals,
            'new_cost': new_cost,
            'was_selected': was_accepted,
            'is_selected': project in new_budget_allocation
        })
    return res


def compute_acceptance_windows(
        instances_dir_paths: str,
        rules: Iterable,
        csv_file: str = "acceptance_windows_analysis.csv",
        only_projects_in_alloc=False,
        num_workers: int = 1):

    all_instances = []
    for file_path in os.listdir(instances_dir_paths):
        if file_path.endswith(".pb"):
            all_instances.append(os.path.join(instances_dir_paths, file_path))
    all_instances.sort(key=quick_get_cardinality_params)

    # Empty the file
    with open(csv_file, "w", encoding="utf-8"):
        pass
    csv_keys = None

    for instance_file_path in all_instances:
        instance, profile = parse_pabulib(instance_file_path)
        assert isinstance(profile, ApprovalProfile)
        remove_too_expensive_projects(instance)

        project_jobs = []
        for rule in rules:
            alloc = rule(instance, profile)
            if only_projects_in_alloc:
                projects = alloc
            else:
                projects = instance
            for p in projects:
                project_jobs.append((instance_file_path, rule, p, p in alloc))

        project_jobs.sort(key=lambda x: x[2].cost, reverse=True)

        pool = Pool(processes=num_workers)

        print("=" * 40, f"\nLaunching pool on {instance.file_name} (n={profile.num_ballots()}, m={len(instance)}). {len(project_jobs)} jobs found.")

        # Run the pool and write the csv files as it goes.
        num_computed = 0
        for res in pool.imap_unordered(compute_acceptance_windows_for_project, project_jobs):
            if res:
                for line in res:
                    with open(csv_file, "a", newline='', encoding="utf-8") as f:
                        writer = csv.writer(f, delimiter=";")
                        if csv_keys is None:
                            writer.writerow(line.keys())
                            csv_keys = line.keys()
                        writer.writerow((line[k] for k in csv_keys))
                num_computed += 1
                print(
                    f"[{num_computed}/{len(project_jobs)}] {res[0]['instance']}: project {res[0]['project']} with {res[0]['rule']} done.")

if __name__ == '__main__':
    # Folder with the instances
    current_file_path = os.path.dirname(os.path.abspath(__file__))
    instances_path = os.path.join(os.path.dirname(current_file_path), "instances")
    selected_instance_path = os.path.join(instances_path, "acceptance_windows_tests")

    # Rules
    all_rules = [
        # mes_add1_cost,
        # mes_add1_card,
        mes_cost,
        mes_card,
        greed_cost,
        greed_card,
        sequential_phragmen
    ]

    init_time = time.time()
    compute_acceptance_windows(selected_instance_path, all_rules)
    print("Total time brute_force: ", time.time() - init_time)
