"""Script to plot training and validation loss/metrics curves from experiment CSV logs for Age Estimation."""

import argparse
from pathlib import Path
from typing import List, Tuple, Union

import matplotlib.pyplot as plt
import pandas as pd

from src.utils import get_project_root, get_simu_params


def format_title_from_folder(folder_path: Union[str, Path]) -> str:
    """
    Dynamically format experiment folder name into a multi-line plot title.
    
    Args:
        folder_path: Path to the experiment folder.

    Returns:
        Formatted title string.
    """
    folder_path = Path(folder_path)
    params = get_simu_params(folder_path)
    if not params:
        return folder_path.name
    
    formatted_params = [f"{key}={value}" for key, value in params.items()]

    chunk_size = 5
    lines = [
        ", ".join(formatted_params[i : i + chunk_size])
        for i in range(0, len(formatted_params), chunk_size)
    ]
    return "\n".join(lines)


def plot_loss_curve(csv_path: Path) -> Path:
    """
    Plots Train vs Validation Loss/MAE curves from a log.csv file.

    Args:
        csv_path: Path to the log.csv file.

    Returns:
        Path to saved loss_curve.png image.
    """
    df = pd.read_csv(csv_path)

    if "train_loss" not in df.columns or "val_loss" not in df.columns:
        raise ValueError(f"CSV file {csv_path} must contain 'train_loss' and 'val_loss' columns.")

    # Plot loss curves
    plt.figure(figsize=(10, 5))
    plt.plot(df["epoch"], df["train_loss"], label="Train Loss", color="tab:blue", linestyle="--", marker="o", markersize=3)
    plt.plot(df["epoch"], df["val_loss"], label="Validation Loss", color="tab:orange", linestyle="-", marker="s", markersize=3)
    plt.title(f"{format_title_from_folder(csv_path.parent)}\nLoss Curve")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid()

    output_file = csv_path.parent / "loss_curve.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()

    return output_file


def discover_csvs(search_path: Path) -> list[Path]:
    """
    Recursively discovers log.csv files, skipping Optuna HPO trial logs.
    
    Args:
        search_path: Directory or file path to search for CSV logs.

    Returns:
        List of discovered CSV file paths.
    """
    if search_path.is_file():
        return [search_path] if search_path.name == "log.csv" or search_path.suffix == ".csv" else []

    return sorted(
        path for path in Path(search_path).rglob("*.csv")
        if path.is_file() and path.name == "log.csv"
    )


def run(args: argparse.Namespace) -> Tuple[int, List[str]]:
    """
    Executes loss curve plotting for all discovered CSV files in the specified directory.
    
    Args:
        args: Parsed command-line arguments.

    Returns:
        Tuple of (number of plots saved, list of skipped files).
    """
    search_dir = Path(args.dir)
    project_root_path = get_project_root()

    if not search_dir.is_absolute():
        search_dir = project_root_path / search_dir

    csv_paths = discover_csvs(search_dir)
    if not csv_paths:
        raise SystemExit(f"No CSV files found in {search_dir}")
    
    saved = 0
    skipped: List[str] = []

    for csv_path in csv_paths:
        try:
            out_path = plot_loss_curve(csv_path)
            print(f"Saved plot to: {out_path}")
            saved += 1
        except Exception as exc:  
            skipped.append(f"{csv_path}: {exc}")

    return saved, skipped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draw Valence, Arousal, and Dominance histograms for VAD CSV datasets.",
    )
    parser.add_argument(
        "--dir",
        type=str,
        required=True,
        help="Directory containing log csv files and where the loss curve images will be saved.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    saved, skipped = run(args)

    print(f"Plotted {saved} dataset(s).")
    if skipped:
        print("Skipped datasets:")
        for item in skipped:
            print(f"- {item}")


if __name__ == "__main__":
    main()