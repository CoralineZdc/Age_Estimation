import subprocess
import sys

DATASETS = ["utkface", "agedb"]


def run_command(cmd: list[str]) -> None:
    print(f"\nRunning command:\n{' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Error executing command: {' '.join(cmd)}")
        sys.exit(result.returncode)


def main() -> None:
    for dataset in DATASETS:
        print(f"\n==================================================")
        print(f" Starting Optuna search for dataset: {dataset}")
        print(f"==================================================")

        optuna_cmd = [
            sys.executable,
            "-m",
            "run_HPO",
            "--dataset",
            dataset,
            "--pretrained",
            "--freezed",
            "--n_trials",
            "30",
            "--data_augmentation",
            "--resume_study",
            "--input_size",
            "224",
            "--use_amp",
        ]
        run_command(optuna_cmd)

    print("\n==================================================")
    print(" Running Log Analysis")
    print("==================================================")
    analysis_cmd = [
        sys.executable,
        "-m",
        "src.evaluation.analyze_HPO_log",
        "--save",
    ]
    run_command(analysis_cmd)

    print("\nAll experiments and analyses completed successfully!")


if __name__ == "__main__":
    main()