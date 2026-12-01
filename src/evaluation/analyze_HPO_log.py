"""Optuna HPO log analysis, statistical importance testing, and interactive reporting for Age Estimation."""

import argparse
from io import StringIO
from pathlib import Path
import re
import sys
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from src.utils import get_project_root


class TeeOutput:
    """Helper class to write output simultaneously to stdout and a report file."""
    def __init__(self, filepath: Optional[Path]):
        self.filepath = filepath
        self.file = None
        self.stdout = sys.stdout

    def __enter__(self):
        if self.filepath:
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
            self.file = open(self.filepath, "w", encoding="utf-8")
            sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            sys.stdout = self.stdout
            self.file.close()

    def write(self, data: str) -> None:
        self.stdout.write(data)
        if self.file:
            self.file.write(data)

    def flush(self) -> None:
        self.stdout.flush()
        if self.file:
            self.file.flush()


def discover_optuna_csvs(search_dir: Path) -> List[Path]:
    """
    Recursively find all Optuna trial CSV files in subdirectories, sorted by modification time.
    """
    if not search_dir.exists():
        return []
    
    csv_files = [
        path for path in search_dir.rglob("*.csv")
        if path.is_file() and ("optuna" in path.name.lower() or path.name.endswith("_trials.csv") or "hpo" in path.name.lower())
    ]
    
    return sorted(csv_files, key=lambda p: p.stat().st_mtime, reverse=True)


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """
    Loads CSV log and normalizes column headers across custom and Optuna-exported formats.
    """
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        with open(csv_path, "r", encoding="utf-8") as f:
            lines = [re.sub(r'(?<!")(\[[^\]]+\])(?!")', r'"\1"', line) for line in f]
        df = pd.read_csv(StringIO("".join(lines)), engine="python", on_bad_lines="skip")

    if "trial_id" in df.columns and "trial_num" not in df.columns:
        df["trial_num"] = df["trial_id"]
    elif "number" in df.columns and "trial_num" not in df.columns:
        df["trial_num"] = df["number"]

    # Strip Optuna 'params_' prefix if present
    rename_dict = {col: col.replace("params_", "") for col in df.columns if col.startswith("params_")}
    df = df.rename(columns=rename_dict)

    # Normalize numeric types
    non_numeric = {"status", "model", "dataset", "optimizer", "optimizer", "scheduler", "weights_source", "criterion"}
    for col in df.columns:
        if col not in non_numeric and not col.startswith("_"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def get_parameter_lists(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Extracts categorical and numeric hyperparameter columns that vary across trials."""
    exclude = {
        "trial_num", "status", "state", "duration_sec", "duration",
        "val_mae", "val_loss", "value", "mae", "loss",
        "rank_score", "log_rank_score", "is_pruned"
    }

    target_numerics = [
        "batch_size", "learning_rate", "dropout_rate", "data_augmentation_param",
        "lr_factor", "lr_patience", "lr_threshold", "input_size", "epochs"
    ]
    target_categoricals = ["model", "dataset", "optimizer", "scheduler"]

    cat_cols, num_cols = [], []
    eval_df = df[df["status"].isin(["COMPLETE", "PRUNED"])] if "status" in df.columns else df

    for col in df.columns:
        if col in exclude or col.startswith("_"):
            continue

        valid_series = eval_df[col].dropna()
        if valid_series.nunique() <= 1:
            continue

        if col in target_categoricals:
            cat_cols.append(col)
        elif col in target_numerics or pd.api.types.is_numeric_dtype(df[col]):
            num_cols.append(col)
        else:
            cat_cols.append(col)

    return sorted(list(set(cat_cols))), sorted(list(set(num_cols)))


def format_num(val) -> str:
    """Utility helper for formatting numbers cleanly."""
    if pd.isna(val) or val == "N/A":
        return "N/A"
    try:
        val = float(val)
    except (ValueError, TypeError):
        return str(val)

    if val.is_integer():
        return f"{int(val)}"
    if abs(val) < 0.001 or abs(val) > 1000:
        return f"{val:.2e}"
    return f"{val:.4f}"


def format_time(seconds: float) -> str:
    """Formats duration in seconds into readable format."""
    if pd.isna(seconds):
        return "N/A"
    if seconds < 60:
        return f"{seconds:.2f}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{int(m)}m {int(s)}s ({seconds:.1f}s)"
    h, m = divmod(m, 60)
    return f"{int(h)}h {int(m)}m ({seconds:.1f}s)"


def generate_best_run_command(csv_path: Path, best_row: pd.Series) -> str:
    """Constructs the exact executable CLI command for the best trial."""
    cmd_args = ["python", "-m", "train"]
    
    known_args = [
        "epochs", "dataset", "input_size", "batch_size", 
        "model", "pretrained", "weights_source", "freezed", "unfreeze_epoch",
        "head_lr", "backbone_lr", "dropout_rate", 
        "optimizer", "scheduler", "lr_factor", "lr_patience", "weight_decay"   
    ]

    csv_path_args = csv_path.stem.split("_")
    for arg in known_args:
        split_arg = arg.split("_")
        if len(split_arg) > 1:
            if split_arg[0] in csv_path_args:
                id_arg = csv_path_args.index(split_arg[0])
                if id_arg + 1 < len(csv_path_args) and split_arg[1] in csv_path_args[id_arg + 1]:
                    new_arg = "_".join(csv_path_args[id_arg:id_arg + 1])
                    print(split_arg, new_arg)
                    csv_path_args.pop(id_arg)
                    csv_path_args.pop(id_arg)
                    csv_path_args.insert(id_arg, new_arg)
    for arg in csv_path_args:
        key, value = arg.split("-", 1) if "-" in arg else (arg, None)
        if key in known_args:
            cmd_args.append(f"--{key} {value}" if value else f"--{key}")
    
    for arg in known_args:
        if arg in best_row and pd.notna(best_row[arg]) and str(best_row[arg]) != "N/A":
            arg_value = best_row[arg]
            if isinstance(arg_value, float) and arg_value.is_integer():
                arg_value = int(arg_value)
            cmd_args.append(f"--{arg} {arg_value}") if f"--{arg} {arg_value}" not in cmd_args else None

    if "children_only" in csv_path.stem:
        cmd_args.append("--children_only")
    if "data_augmentation" in csv_path.stem:
        cmd_args.append("--data_augmentation")

    return " ".join(cmd_args)


def print_categorical_table(df: pd.DataFrame, cat_cols: List[str]) -> None:
    """Prints categorical summary table including prune rates."""
    if not cat_cols:
        return

    header = "+-------------------+---------------------+-------+-----------+-----------+-----------+------------+"
    print("\n[ CATEGORICAL PARAMETER SUMMARY ]")
    print(header)
    print(f"| {'Parameter':<17} | {'Category Value':<19} | {'Total':<5} | {'Mean Loss':<9} | {'Min Loss':<9} | {'Max Loss':<9} | {'Prune %':<10} |")
    print(header)

    for col in cat_cols:
        if col not in df.columns:
            continue
        
        completed = df[df["status"] == "COMPLETE"]
        group_comp = completed.groupby(col)["val_loss"].agg(["count", "mean", "min", "max"]).reset_index()
        group_all = df.groupby(col)["status"].agg(total="count", pruned=lambda s: (s.str.startswith("PRUNED")).sum()).reset_index()
        
        merged = pd.merge(group_all, group_comp, on=col, how="left").sort_values(by="mean", ascending=True).reset_index(drop=True)
        
        for i, row in merged.iterrows():
            param_name = col if i == 0 else ""
            mean_str = f"{row['mean']:.4f}" if pd.notna(row['mean']) else "N/A"
            max_str = f"{row['max']:.4f}" if pd.notna(row['max']) else "N/A"
            min_str  = f"{row['min']:.4f}" if pd.notna(row['min']) else "N/A"
            
            prune_rate = (row["pruned"] / row["total"]) * 100 if row["total"] > 0 else 0.0
            prune_str = f"{prune_rate:.1f}% ({int(row['pruned'])})"
            
            print(f"| {param_name:<17} | {str(row[col]):<19} | {int(row['total']):<5} | {mean_str:<9} | {min_str:<9} | {max_str:<9} | {prune_str:<10} |")
        
        print(header)


def run_prune_propensity_test(df: pd.DataFrame, cat_cols: List[str], num_cols: List[str]) -> None:
    """Identifies which parameter values trigger trial pruning."""
    if not cat_cols and not num_cols:
        return

    print("\n[ PRUNE PROPENSITY ANALYSIS (Parameters Triggering Pruning) ]")
    
    eval_df = df[df["status"].notna()].copy()
    eval_df["is_pruned"] = eval_df["status"].str.startswith("PRUNED").astype(int)

    if len(eval_df) < 5 or eval_df["is_pruned"].nunique() < 2:
        print("Requires both completed and pruned trials to compute prune propensity.")
        return

    results = []

    for col in cat_cols:
        if col in eval_df.columns:
            sub_df = eval_df.dropna(subset=[col])
            if sub_df[col].nunique() > 1 and sub_df["is_pruned"].nunique() > 1:
                contingency = pd.crosstab(sub_df[col], sub_df["is_pruned"])
                if contingency.shape[0] > 1 and contingency.shape[1] > 1:
                    _, p_val, _, _ = stats.chi2_contingency(contingency)
                    prune_rates = sub_df.groupby(col)["is_pruned"].mean()
                    worst_cat = prune_rates.idxmax()
                    highest_rate = prune_rates.max() * 100

                    results.append({
                        "Parameter": col, "Type": "Categorical", "Prune Test": "Chi-Square", "p-value": p_val, 
                        "Prune Trigger Risk": f"Value '{worst_cat}' ({highest_rate:.0f}% pruned)"
                    })

    for col in num_cols:
        if col in eval_df.columns:
            sub_df = eval_df.dropna(subset=[col])
            pruned_vals = sub_df[sub_df["is_pruned"] == 1][col]
            completed_vals = sub_df[sub_df["is_pruned"] == 0][col]

            if len(pruned_vals) >= 1 and len(completed_vals) >= 1 and sub_df[col].nunique() > 1:
                _, p_val = stats.mannwhitneyu(pruned_vals, completed_vals, alternative="two-sided")
                med_pruned, med_comp = pruned_vals.median(), completed_vals.median()
                direction = "High values" if med_pruned > med_comp else ("Low values" if med_pruned < med_comp else "Equal median")

                results.append({
                    "Parameter": col, "Type": "Numeric", "Prune Test": "Mann-Whitney U",
                    "p-value": p_val, "Prune Trigger Risk": f"{direction} (Med: {format_num(med_pruned)})"
                })

    if not results:
        print("No parameter variance detected across trial status outcomes.")
        return

    p_values = [r["p-value"] for r in results if pd.notna(r["p-value"])]
    if p_values:
        q1, q2, q3 = np.percentile(p_values, [25, 50, 75])
        for r in results:
            p = r["p-value"]
            r["Prune Signif."] = "N/A" if pd.isna(p) else ("***" if p <= q1 else ("**" if p <= q2 else ("*" if p <= q3 else "ns")))

    res_df = pd.DataFrame(results)[["Parameter", "Type", "Prune Test", "p-value", "Prune Signif.", "Prune Trigger Risk"]].sort_values(by="p-value").reset_index(drop=True)
    print(res_df.to_string(index=False))


def run_statistical_importance_test(df: pd.DataFrame, cat_cols: List[str], num_cols: List[str]) -> None:
    """Statistical importance tests with penalized rank imputation for pruned runs."""
    print("\n[ STATISTICAL PARAMETER IMPORTANCE & RECOMMENDATIONS ]")
    eval_df = df[df["status"].notna()].copy()
    completed_df = eval_df[eval_df["status"] == "COMPLETE"]

    if len(completed_df) == 0:
        print("No completed trials found to infer baseline metrics.")
        return

    penalty_val = completed_df["val_loss"].max() * 1.2
    eval_df["rank_score"] = eval_df["val_loss"].fillna(penalty_val)
    eval_df["log_rank_score"] = np.log10(eval_df["rank_score"])

    n_top = max(3, int(np.ceil(len(completed_df) * 0.25)))
    top_df = completed_df.sort_values(by="val_loss", ascending=True).head(n_top)
    best_trial = completed_df.sort_values(by="val_loss", ascending=True).iloc[0]

    results = []
    for col in cat_cols:
        if col in eval_df.columns and eval_df[col].nunique() > 1:
            groups = [group["log_rank_score"].values for _, group in eval_df.groupby(col)]
            _, p_val = stats.kruskal(*groups) if len(groups) > 1 else (0.0, 1.0)
            top_choices = top_df[col].value_counts()

            results.append({
                "Parameter": col, "Type": "Categorical", "p-value": p_val,
                "Recommended (Top 25%)": str(top_choices.index[0]) if not top_choices.empty else "N/A",
                "Best Trial (#1)": str(best_trial[col])
            })

    for col in num_cols:
        if col in eval_df.columns and eval_df[col].nunique() > 1:
            sub_df = eval_df.dropna(subset=[col, "log_rank_score"])
            if len(sub_df) > 2:
                _, p_val = stats.spearmanr(sub_df[col], sub_df["log_rank_score"])
                min_v, max_v = top_df[col].min(), top_df[col].max()
                rec_str = format_num(min_v) if min_v == max_v else f"[{format_num(min_v)} - {format_num(max_v)}]"
                results.append({
                    "Parameter": col, "Type": "Numeric", "p-value": p_val,
                    "Recommended (Top 25%)": rec_str, "Best Trial (#1)": format_num(best_trial[col])
                })

    if not results:
        print("No parameters varied sufficiently across recorded trials.")
        return

    p_values = [r["p-value"] for r in results if pd.notna(r["p-value"])]
    if p_values:
        q1, q2, q3 = np.percentile(p_values, [25, 50, 75])
        for r in results:
            p = r["p-value"]
            r["Signif."] = "N/A" if pd.isna(p) else ("***" if p <= q1 else ("**" if p <= q2 else ("*" if p <= q3 else "ns")))

    res_df = pd.DataFrame(results)[["Parameter", "Type", "p-value", "Signif.", "Recommended (Top 25%)", "Best Trial (#1)"]].sort_values(by="p-value").reset_index(drop=True)
    print(res_df.to_string(index=False))



def analyze_trials(csv_path: Path, top_k: int = 5, save: bool = False, output_dir: Path = Path("./output/optuna_logs")) -> None:
    """Executes full analysis and optionally logs output to file."""
    report_path = output_dir / f"{csv_path.stem}_analysis.txt" if save else None

    with TeeOutput(report_path):
        df = load_and_clean_data(csv_path)

        print("=" * 80)
        print(f" OPTUNA AGE ESTIMATION HPO ANALYSIS: {csv_path.name}")
        print("=" * 80)

        completed_df = df[(df["status"] == "COMPLETE") & (df["val_loss"].notna())].copy()
        print("\n[ EXECUTION OVERVIEW ]")
        print(f"Total Trials Recorded : {len(df)}")
        print(f"Completed Trials     : {len(completed_df)}")

        if len(completed_df) == 0:
            print("\nNo completed trials found in log. Exiting analysis.")
            return
        
        if "duration_sec" in df.columns and df["duration_sec"].notna().any():
            durations = df["duration_sec"].dropna()
            print(f"Mean Trial Duration  : {format_time(durations.mean())}")
            print(f"Min Trial Duration   : {format_time(durations.min())}")
            print(f"Max Trial Duration   : {format_time(durations.max())}")

        best_row = completed_df.loc[completed_df["val_loss"].idxmin()]
        best_cmd = generate_best_run_command(csv_path, best_row)
        print(f"\n[ BEST TRIAL COMMAND LINE ]\n{best_cmd}")
        
        print(f"\n[ TOP {top_k} BEST CONFIGURATIONS ]")
        top_trials = completed_df.sort_values(by="val_loss", ascending=True).head(top_k)
        
        meta_cols = ["trial_num", "val_loss", "duration_sec"]
        meta_present = [c for c in meta_cols if c in top_trials.columns]
        hp_present = [c for c in top_trials.columns if c not in meta_cols and not c.startswith("_")]
        display_cols = meta_present + hp_present

        fixed_cols = csv_path.stem.split("_")
        for col in display_cols:
            col_split = col.split("_")
            if len(col_split) > 1 and col_split[0] in fixed_cols:
                if col_split[1] in fixed_cols[fixed_cols.index(col_split[0]) + 1:]:
                    display_cols.remove(col)
            else:
                if col in fixed_cols:
                    display_cols.remove(col)
        if "status" in display_cols:
            display_cols.remove("status")
        if "val_mae" in display_cols and "val_loss" in display_cols:
            display_cols.remove("val_mae")
        
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1000)
        pd.set_option("display.max_colwidth", None)
        print(top_trials[display_cols].to_string(index=False))

        cat_cols, num_cols = get_parameter_lists(df)
        print_categorical_table(df, cat_cols)
        run_statistical_importance_test(df, cat_cols, num_cols)
        run_prune_propensity_test(df, cat_cols, num_cols)


def main() -> None:
    """Main entry point for command-line execution."""
    parser = argparse.ArgumentParser(description="Analyze Optuna Age Estimation Trial CSV Logs")
    parser.add_argument("--csv_path", type=str, nargs="?", default=None, help="Optional path to trial CSV file")
    parser.add_argument("--search_dir", type=str, default="./output", help="Directory to search if csv_path is not specified")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top trials to display")
    parser.add_argument("--save", action="store_true", help="Save text report of the analysis output")
    parser.add_argument("--output_dir", type=str, default="./output/hpo", help="Directory where saved report files are stored")

    args = parser.parse_args()
    save_dir = Path(args.output_dir)

    if args.csv_path:
        target_path = Path(args.csv_path)
        if not target_path.exists():
            raise FileNotFoundError(f"Error: File '{target_path}' not found.")
        analyze_trials(target_path, top_k=args.top_k, save=args.save, output_dir=save_dir)
    else:
        search_path = Path(args.search_dir)
        discovered = discover_optuna_csvs(search_path)
        if not discovered:
            raise FileNotFoundError(f"No Optuna trial CSVs found in '{search_path.resolve()}'.")
            
        print(f"Discovered {len(discovered)} Optuna CSV log file(s). Analyzing all studies:")
        for study in discovered:
            analyze_trials(study, top_k=args.top_k, save=args.save, output_dir=save_dir)


if __name__ == "__main__":
    main()