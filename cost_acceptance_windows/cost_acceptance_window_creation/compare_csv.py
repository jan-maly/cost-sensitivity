import csv
import os.path
from collections import Counter

def load_csv_lines(path):
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        return [str(row).replace("modified_", "") for row in reader]

def compare_csvs(file1, file2):
    lines1 = Counter(load_csv_lines(file1))
    lines2 = Counter(load_csv_lines(file2))

    if lines1 == lines2:
        print("The CSV files contain the same rows (ignoring order).")
        return

    # Rows present more times in file1 than file2
    extra_in_1 = lines1 - lines2
    # Rows present more times in file2 than file1
    extra_in_2 = lines2 - lines1


    print(f"The CSV files differ: {len(extra_in_1)} extra in {file1} and {len(extra_in_2)} extra in {file2}.\n")

    if extra_in_1:
        print("Rows present in", file1, "but missing or fewer in", file2, ":")
        for row, count in extra_in_1.items():
            print(f"  {row}  (extra {count} time(s))")

    print()

    if extra_in_2:
        print("Rows present in", file2, "but missing or fewer in", file1, ":")
        for row, count in extra_in_2.items():
            print(f"  {row}  (extra {count} time(s))")


def main():
    current_file_dir = os.path.dirname(os.path.abspath(__file__))

    compare_csvs(os.path.join(current_file_dir, "acceptance_windows_analysis.csv"), os.path.join(current_file_dir, "acceptance_windows_analysis_phantom.csv"))

if __name__ == "__main__":
    main()