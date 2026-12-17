import os

import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib import pyplot as plt

def detect_inversions(csv_path: str):
    df = pd.read_csv(csv_path, sep=';', dtype={'project': str})

    # Ensure correct type
    df['is_selected'] = df['is_selected'].astype(bool)
    df = df.sort_values(['instance', 'rule', 'project', 'iteration'])

    inversions = []

    # Group by instance, rule, project
    for (instance, rule, project), g in df.groupby(['instance', 'rule', 'project']):
        seq = g['is_selected'].tolist()
        iters = g['iteration'].tolist()

        # Detect pattern True -> False -> True
        had_true = False
        had_drop = False
        inverted = False

        for s in seq:
            if s and not had_true:
                had_true = True
            elif not s and had_true:
                had_drop = True
            elif s and had_drop:
                inverted = True
                break  # no need to check further

        if inverted:
            inversions.append({
                'instance': instance,
                'rule': rule,
                'project': project,
                'iterations': iters,
                'selection_pattern': seq
            })

    if inversions:
        print("Inversions found:")
        for inv in inversions:
            print(f" - {inv['instance']} | {inv['rule']} | Project {inv['project']}")
            print(f"   Pattern: {inv['selection_pattern']}")
        print(f"\nTotal inversions: {len(inversions)}")
    else:
        print("No inversions found.")

    return inversions


def safe_eval_fraction(x):
    """
    Convert strings like '7000/11' or '275491/503394' into float values.
    If already numeric, return as float. If invalid, return np.nan.
    """
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    x = str(x).strip()
    try:
        if '/' in x:
            num, den = x.split('/')
            return float(num) / float(den)
        return float(x)
    except Exception:
        return np.nan

def float_formatter(value, num_digits=2):
    """Format a float to display only a certain number of digits. Unnecessary 0s are not
    displayed."""
    value = float(value)
    if num_digits is None:
        formatted_value = str(value)
    else:
        formatted_value = f"{value:.{num_digits}f}"

    # Remove trailing zeros and decimal point if needed
    if "." in formatted_value:
        formatted_value = formatted_value.rstrip("0").rstrip(".")

    return formatted_value


def plot_acceptance_windows(csv_path: str, output_dir: str = None):
    # Read the CSV
    df = pd.read_csv(csv_path, sep=';', dtype={'project': str})

    # Ensure correct data types
    numeric_cols = ['iteration', 'num_approvals', 'original_cost', 'new_num_approvals', 'new_cost', 'budget_limit', 'num_ballots']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].map(safe_eval_fraction)
    df['is_selected'] = df['is_selected'].astype(bool)
    df['was_selected'] = df['was_selected'].astype(bool)

    # For convenience, sort data
    df = df.sort_values(['instance', 'rule', 'project', 'iteration'])

    # Group by instance and rule to make one plot per pair
    grouped = df.groupby(['instance', 'rule'])

    for (instance, rule), group in grouped:
        plt.figure(figsize=(10, 6))

        # Keep only selected points
        selected = group[group['is_selected']]

        projects = sorted(group['project'].unique())

        palette = plt.get_cmap('tab10')
        color_map = {p: palette(i % 10) for i, p in enumerate(projects)}

        for project, proj_data in selected.groupby('project'):
            proj_data = proj_data.sort_values('iteration')

            # Split into consecutive segments
            segments = []
            current_segment = [proj_data.iloc[0]]
            segments_iteration_numbers = []
            current_segment_iteration_numbers = [int(proj_data.iloc[0]['iteration'])]
            for i in range(1, len(proj_data)):
                if proj_data.iloc[i]['iteration'] == proj_data.iloc[i - 1]['iteration'] + 1:
                    current_segment.append(proj_data.iloc[i])
                    current_segment_iteration_numbers.append(int(proj_data.iloc[i]['iteration']))
                else:
                    segments.append(pd.DataFrame(current_segment))
                    current_segment = [proj_data.iloc[i]]
                    segments_iteration_numbers.append(current_segment_iteration_numbers)
                    current_segment_iteration_numbers = [int(proj_data.iloc[i]['iteration'])]
            segments.append(pd.DataFrame(current_segment))
            segments_iteration_numbers.append(current_segment_iteration_numbers)

            # Plot each segment using the SAME color for this project
            color = color_map[project]
            for seg in segments:
                plt.plot(
                    seg['iteration'],
                    [str(project)] * len(seg),
                    marker='o',
                    linewidth=2,
                    markersize=6,
                    zorder=2,
                    color=color,
                )

        # --- Extract single budget limit ---
        budget_limit = group['budget_limit'].iloc[0] if 'budget_limit' in group.columns else None

        # --- Build Y-tick labels with normalized cost and approvals ---
        y_labels, projects_sorted = [], []
        for project, proj_data in group.groupby('project'):
            orig_cost = proj_data['original_cost'].iloc[0]
            num_app = proj_data['num_approvals'].iloc[0]
            norm_cost = orig_cost / budget_limit if budget_limit and budget_limit != 0 else None
            label = f"{project} (c={norm_cost:.2f}, app={int(num_app)})"
            y_labels.append(label)
            projects_sorted.append(project)

        plt.yticks(
            ticks=range(len(y_labels)),
            labels=y_labels
        )

        # --- Highlight was_selected projects in green ---
        projects_info = group.groupby('project')['was_selected'].any().to_dict()
        ax = plt.gca()
        for tick_label in ax.get_yticklabels():
            project_id = tick_label.get_text().split(" ")[0]
            if projects_info.get(project_id, False):
                tick_label.set_color('green')
                tick_label.set_fontweight('bold')

        # Style
        sns.despine()
        plt.title(f"{instance} — {rule}\nb = {int(budget_limit)}", fontsize=14)
        plt.xlabel("Iteration", fontsize=12)
        plt.ylabel("Project", fontsize=12)
        plt.yticks(rotation=0)
        plt.tight_layout()

        # Save or show
        if output_dir:
            import os
            os.makedirs(output_dir, exist_ok=True)
            filename = f"{rule}_{instance}.pdf".replace('/', '_')
            plt.savefig(os.path.join(output_dir, filename), dpi=200)
            plt.close()
        else:
            plt.show()



if __name__ == '__main__':
    plot_dir = 'acceptance_windows_plots'
    os.makedirs(plot_dir, exist_ok=True)
    detect_inversions('acceptance_windows_analysis.csv')
    plot_acceptance_windows('acceptance_windows_analysis.csv', plot_dir)
