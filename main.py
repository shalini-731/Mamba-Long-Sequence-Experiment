
import subprocess
import sys
import os


def run_step(script_name):

    print("\n" + "=" * 60)
    print("RUNNING:", script_name)
    print("=" * 60)

    result = subprocess.run(
        [sys.executable, script_name],
        check=False
    )

    if result.returncode != 0:
        print("\nERROR: Execution failed in", script_name)
        sys.exit(result.returncode)

    print("\nCOMPLETED:", script_name)


def main():

    print("\nMAMBA LONG SEQUENCE EXPERIMENT")
    print("=" * 60)

    required_files = [
        "dataset/PJME_hourly.csv",
        "preprocessing.py",
        "train.py",
        "evaluate.py"
    ]

    for file_path in required_files:

        if not os.path.exists(file_path):
            print("Missing required file:", file_path)
            sys.exit(1)

    run_step("preprocessing.py")
    run_step("train.py")
    run_step("evaluate.py")

    print("\n" + "=" * 60)
    print("EXPERIMENT 2 COMPLETED SUCCESSFULLY!")
    print("=" * 60)

    print("\nFinal output files:")
    print("results/training_comparison.csv")
    print("results/model_comparison.csv")
    print("results/comparison_graphs/")


if __name__ == "__main__":
    main()
