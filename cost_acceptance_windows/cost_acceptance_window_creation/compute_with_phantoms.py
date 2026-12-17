import csv
import os
import random
import time
from collections.abc import Iterable
from multiprocessing import Pool

from pabutools.election import parse_pabulib

from expe_code_acceptance_windows.compute_brute_force import quick_get_cardinality_params
from expe_code_acceptance_windows.phantom_modified_rules import add_phantom_projects, modified_mes_add1_cost, \
    modified_mes_add1_card, modified_mes_cost, modified_mes_card, modified_greed_cost, modified_greed_card, \
    modified_sequential_phragmen
from expe_code_acceptance_windows.settings import NUM_NEW_APPROVAL_SCORES, FIX_APP_SCORE_STRATEGY, \
    CONSTANT_WORTHINESS_FACTOR


def compute_with_phantom_on_instance(instance_file_path_rules):
    """ Auxiliary function used by the Pool of the compute_on_all_instances function. Basically runs the phantom
    approach on a given instance."""

    # Seed is fixed to allow for replicability (you can choose another number :p)
    random.seed(5864)

    instance_file_path, rules = instance_file_path_rules
    instance, profile = parse_pabulib(instance_file_path)

    initial_allocs = {r.__name__: r(instance, profile) for r in rules}

    res = []
    # print(f"Computing {instance.file_name} with n={profile.num_ballots()}, m={len(instance)}")
    for project in instance:
        modified_instance, modified_profile, phantom_projects = add_phantom_projects(instance, profile, project, NUM_NEW_APPROVAL_SCORES)

        for rule in rules:
            # print(f"\t[{rule.__name__}] For {project}, n={modified_profile.num_ballots()} and m'={len(modified_instance)}")

            budget_alloc = rule(modified_instance, modified_profile)

            for p in phantom_projects:
                res.append({
                    'instance': instance.file_name,
                    'budget_limit': instance.budget_limit,
                    'num_ballots': profile.num_ballots(),
                    'rule': rule.__name__,
                    'project': project,
                    'fix_app_score_strategy': FIX_APP_SCORE_STRATEGY,
                    'constant_worth_factor': CONSTANT_WORTHINESS_FACTOR,
                    'iteration': p.iteration_index,
                    'num_approvals': p.old_num_app,
                    'original_cost': project.cost,
                    'new_num_approvals': p.new_num_app,
                    'new_cost': p.cost,
                    'was_selected': project in initial_allocs[rule.__name__],
                    'is_selected': p in budget_alloc.phantom_accept
                })
    return res

def compute_on_all_instances(
    instances_dir_path,
    rules: Iterable,
    csv_file: str = "acceptance_windows_analysis_phantom.csv",
    num_workers: int = None,
):
    """Generate the CSV file corresponding to phantom approach on all the instances in instances_dir_path."""
    all_instances = []
    for file_path in os.listdir(instances_dir_path):
        if file_path.endswith(".pb"):
            all_instances.append(os.path.join(instances_dir_path, file_path))
    all_instances.sort(key=quick_get_cardinality_params)
    instance_file_paths_rules = [(i, rules) for i in all_instances]

    # Empty the file
    with open(csv_file, "w", encoding="utf-8"):
        pass
    csv_keys = None

    pool = Pool(processes=num_workers)

    num_computed = 0
    for res in pool.imap_unordered(compute_with_phantom_on_instance, instance_file_paths_rules):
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
            f"[{num_computed}/{len(instance_file_paths_rules)}] {res[0]['instance']} done.")


def main():
    # Folder with the instances
    current_file_path = os.path.dirname(os.path.abspath(__file__))
    instances_path = os.path.join(os.path.dirname(current_file_path), "instances")
    selected_instance_path = os.path.join(instances_path, "test_minus")

    # Rules
    # NOTE: Modified Add1 is not correct (and will never be)
    all_rules = [
        # modified_mes_add1_cost,
        # modified_mes_add1_card,
        modified_mes_cost,
        modified_mes_card,
        modified_greed_cost,
        modified_greed_card,
        modified_sequential_phragmen,
    ]

    init_time = time.time()
    compute_on_all_instances(selected_instance_path, all_rules)
    print("Total time phantom: ", time.time() - init_time)


if __name__ == '__main__':
    main()