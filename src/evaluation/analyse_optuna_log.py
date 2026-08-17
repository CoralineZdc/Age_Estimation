import argparse
import sys
import pandas as pd
from pathlib import Path
import os
from typing import Any, Optional, Dict

# Navigate UP 3 levels: training -> src -> Age_Estimation
project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils.parsing_utils import parse_csv_strings, repo_root


def filter_complete_trials(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter the DataFrame to only include complete trials.
    A trial is considered complete if it has a non-null 'value' and 'params_dataset'.
    """
    if "state" not in df.columns:
        raise ValueError("DataFrame must contain a 'state' column to filter complete trials.")
    return df[df["state"] == "COMPLETE"]

def analyse_log(path: Path) -> Optional[Dict[str, Any]]:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"Error reading {path}: {e}")
        return None

    if "value" not in df.columns:
        raise ValueError(f"CSV file {path} must contain 'value' column.")

    df_complete = filter_complete_trials(df)

    if df_complete.empty:
        print(f"No complete trials found in {path}.")
        return None

    best_config = df_complete.loc[df_complete['value'].idxmin()]

    stats = {
        "total_trials": len(df),
        "complete_trials": len(df_complete),
        "min_value": df["value"].min(),
        "max_value": df["value"].max(),
        "mean_value": df["value"].mean(),
        "median_value": df["value"].median(),
        "std_value": df["value"].std(),
        "best_config": best_config
    }

    return stats


def analyse_all_logs(logs_dir: Path, log_files: Optional[list[str]] = None) -> tuple[dict[str, dict], dict[str, dict]]:
    "Analyse all log files in the specified directory and return the best configurations for children and overall datasets."
    if not log_files:
        log_files = [f for f in os.listdir(logs_dir) if f.endswith('.csv')]

    children_results = {}
    overall_results = {}
    
    for log_file in log_files:
        log_path = logs_dir / log_file
        if not log_path.exists():
            print(f"Log file {log_path} does not exist. Skipping.")
            continue

        stats = analyse_log(log_path)
        if stats is None:
            continue

        is_children = "children" in log_file.lower()

        if is_children:
            children_results[log_file] = stats
        else:
            overall_results[log_file] = stats

    def sort_key(item):
        return item[1]["min_value"] if "min_value" in item[1] else float('inf')

    children_results = dict(sorted(children_results.items(), key=sort_key))
    overall_results = dict(sorted(overall_results.items(), key=sort_key))

    return children_results, overall_results

def display_results(results: dict, top_n: int = 5):
    if not results:
        print("No results to display.")
        return

    is_children = "children" in next(iter(results)).lower()

    print(f"\n{'='*60}")
    print(f"Top {top_n} configurations for { 'children' if is_children else 'overall' } datasets:")
    print(f"{'='*60}")

    params_to_show = [
        "value", 
        "params_batch_size", "params_data_augmentation_param", "params_dataset", "params_dropout_rate", 
        "params_learning_rate", "params_lr-threshold", "params_lr_factor", "params_lr_patience", 
        "params_model", "params_optimizer"
    ]
    
    for i, (log_file, data) in enumerate(results.items()):
        if i >= top_n:
            break

        config = data.get("best_config", {})
        print(f"\n{i+1} - {log_file}")
        print(f"     Statistics: Complete Trials: {data.get('complete_trials', 'N/A')}/{data.get('total_trials', 'N/A')}, Min={data.get('min_value', 'N/A')}, Max={data.get('max_value', 'N/A')}, Mean={data.get('mean_value', 'N/A')}, Median={data.get('median_value', 'N/A')}, Std={data.get('std_value', 'N/A')}")

        print(f"     Best Configuration:")
        for key in params_to_show:
            if key in config:
                print(f"     - {key.replace('params_', '')}: {config[key]}")


def save_results(children_results: dict, overall_results: dict, output_path: Path):
    """
    Save the best configurations for children and overall datasets to a CSV file.
    """
    data = []

    for population, results in [("children", children_results), ("overall", overall_results)]:
        for log_file, stats in results.items():
            best_config = stats.get("best_config", {})
            row = {
                "population": population,
                "log_file": log_file,
                "total_trials": stats.get("total_trials"),
                "complete_trials": stats.get("complete_trials"),
                "min_value": stats.get("min_value"),
                "max_value": stats.get("max_value"),
                "mean_value": stats.get("mean_value"),
                "median_value": stats.get("median_value"),
                "std_value": stats.get("std_value"),
                "best_batch_size": best_config.get("params_batch_size"),
                "best_data_augmentation_param": best_config.get("params_data_augmentation_param"),
                "best_dataset": best_config.get("params_dataset"),
                "best_dropout_rate": best_config.get("params_dropout_rate"),
                "best_learning_rate": best_config.get("params_learning_rate"),
                "best_lr_threshold": best_config.get("params_lr-threshold"),
                "best_lr_factor": best_config.get("params_lr_factor"),
                "best_lr_patience": best_config.get("params_lr_patience"),
                "best_model": best_config.get("params_model"),
                "best_optimizer": best_config.get("params_optimizer"),
            }
            data.append(row)

    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs_dir", type=str, default=os.path.join(repo_root(), "output/optuna"), help="Directory containing log files (default: logs/)")
    parser.add_argument("--log_files", type=parse_csv_strings, default="", help="Path to the log file")
    parser.add_argument("--save_output", action="store_true", help="If set, will save the best configuration to a CSV file (default: False)")
    parser.add_argument("--output_path", type=str, default=os.path.join(repo_root(), "output/HPO_analysis.csv"), help="Path to save the best configurations CSV (default: output/best_configurations.csv)")
    parser.add_argument("--top_n", type=int, default=5, help="Number of top configurations to display (default: 5)")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    log_files = args.log_files 
    top_n = args.top_n

    children_results, overall_results = analyse_all_logs(logs_dir, log_files)

    display_results(children_results, top_n)
    display_results(overall_results, top_n)

    if args.save_output:
        output_path = Path(args.output_path)
        save_results(children_results, overall_results, output_path)



if __name__ == "__main__":
    main()