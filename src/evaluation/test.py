"""Evaluation script for Age Estimation model testing and MAE/Loss computation."""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.utils import (
    AgeDataset,
    get_project_root,
    get_simu_params,
    get_transforms,
    load_model,
)


def evaluate(
        dataloader: torch.utils.data.DataLoader, 
        model: torch.nn.Module, 
        criterion: torch.nn.Module, 
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"), 
        display: bool = True
    ) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluates an age estimation model on the provided dataloader.

    Args:
        dataloader: PyTorch DataLoader containing evaluation dataset.
        model: PyTorch model instance to evaluate.
        criterion: Loss criterion function (e.g., L1Loss).
        device: Calculation device (CPU or CUDA).
        display: Whether to print visual progress bar.

    Returns:
        Tuple of (average_loss, targets_array, preds_array).
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    total_batches = len(dataloader)

    all_targets, all_preds = [], []

    with torch.no_grad():
        for i, (inputs, targets) in enumerate(dataloader, 1):
            if display:
                progress = i / total_batches
                bar = f"{'█'*int(progress * 20)}{' '*int(20 - int(progress * 20))}"
                print(f"Evaluation on test data: |{bar}| {progress * 100 :.2f}% [{i}/{total_batches}]", end="\r")
            
            inputs, targets = inputs.to(device), targets.to(device)
            if targets.dim() in [0, 1]:
                targets = targets.unsqueeze(targets.dim()) 

            outputs = model(inputs)
            loss = criterion(outputs, targets)  

            batch_size = inputs.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size
            
            all_targets.append(targets.cpu().numpy().flatten())
            all_preds.append(outputs.cpu().numpy().flatten())

    if display:
        print(" " * 80, end="\r")  # Clear the line after evaluation

    avg_loss = total_loss / max(total_samples, 1)

    targets_array = np.concatenate(all_targets)
    preds_array = np.concatenate(all_preds)

    return avg_loss, targets_array, preds_array

def compute_child_mae(targets: np.ndarray, predictions: np.ndarray, child_threshold: float = 16.0) -> Tuple[float, float, float]:
    """
    Computes the Mean Absolute Error (MAE) for child samples based on a specified age threshold.

    Args:
        targets: Array of true age values.
        predictions: Array of predicted age values.
        child_threshold: Age threshold to define child samples.

    Returns:
        Tuple of (MAE, Max error, Min error) for child samples.
    """
    child_mask = targets < child_threshold
    if not np.any(child_mask):
        print("No child samples found.")
        return 0.0, 0.0, 0.0

    child_targets = targets[child_mask]
    child_predictions = predictions[child_mask]

    mae = np.mean(np.abs(child_predictions - child_targets))
    max_error = np.max(np.abs(child_predictions - child_targets))
    min_error = np.min(np.abs(child_predictions - child_targets))

    return float(mae), float(max_error), float(min_error)


def plot_error_per_age(
        targets: np.ndarray,
        predictions: np.ndarray,
        save_path: Optional[Path] = None,
        dataset_name: str = "Dataset",
        model_name: str = "Model",
    ) -> None:
    """
    Plots MAE, signed bias (Pred - True), and sample distribution per true age.

    Args:
        targets: Array of true age values.
        predictions: Array of predicted age values.
        save_path: Optional path to save the resulting plot image.
        dataset_name: Name of dataset for plot title.
        model_name: Model architecture name for plot title.
    """
    true_ages = np.round(targets).astype(int)
    signed_errors = predictions - targets
    abs_errors = np.abs(signed_errors)

    df = pd.DataFrame({
        "true_age": true_ages,
        "abs_error": abs_errors,
        "signed_error": signed_errors,
    })

    stats = (
        df.groupby("true_age")
        .agg(
            mae=("abs_error", "mean"),
            bias=("signed_error", "mean"),
            count=("abs_error", "count"),
        )
        .reset_index()
    )

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Secondary Y-axis: Background sample count bar plot
    ax2 = ax1.twinx()
    ax2.bar(stats["true_age"], stats["count"], alpha=0.18, color="tab:gray", width=0.8, label="Sample Count")
    ax2.set_ylabel("Sample Density (Count)", color="tab:gray", fontsize=10)
    ax2.tick_params(axis="y", labelcolor="tab:gray")
    ax2.grid(False)

    # Primary Y-axis: MAE curve and Signed Bias curve
    line1 = ax1.plot(stats["true_age"], stats["mae"], color="#d62728", linewidth=2.2, marker="o", markersize=3.5, label="MAE (years)")
    line2 = ax1.plot(stats["true_age"], stats["bias"], color="#1f77b4", linewidth=1.8, linestyle="--", label="Signed Bias (Pred - True)")

    ax1.axhline(0, color="black", linestyle=":", alpha=0.6, linewidth=1)
    ax1.set_xlabel("True Age (years)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Prediction Error (years)", fontsize=11, fontweight="bold")
    ax1.set_title(f"Age Prediction Error Profile per True Age ({dataset_name.upper()} - {model_name.upper()})", fontsize=13, fontweight="bold", pad=15)

    # Combine legends from both axes
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", frameon=True)

    ax1.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Error profile plot saved to: {save_path.resolve()}")

    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for the evaluation script."""
    parser = argparse.ArgumentParser(description="Age Estimation Evaluation (MAE & Loss).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"], help="Device to use for evaluation.")
    parser.add_argument("--split", type=str, default="Test", choices=["Test", "Val", "Train"], help="Data split to evaluate on.")
    parser.add_argument("--state_dict_dir", type=str, required=True, help="Path or output directory containing the model weights (.pth).")
    parser.add_argument("--plot", action="store_true", help="If set, will generate and save the error profile plot.")
    return parser


def main()-> None:
    """CLI entry point for the age estimation evaluation script."""
    parser = build_parser()
    args = parser.parse_args()
    device = torch.device(args.device)

    state_dict_dir = Path(args.state_dict_dir)
    if not state_dict_dir.is_absolute():
        state_dict_dir = get_project_root() / "output" / state_dict_dir

    if state_dict_dir.is_dir():
        state_dict_path = next(state_dict_dir.glob("*.pth"), None)
    else:
        state_dict_path = state_dict_dir if state_dict_dir.suffix == ".pth" else None

    if state_dict_path is None or not state_dict_path.exists():
        raise FileNotFoundError(f"State dict file not found in {args.state_dict_dir}")

    # Extract simulation parameters from the state dict path
    simu_params = get_simu_params(state_dict_path)
    age = simu_params.get("age", "all").lower()
    dataset_name = simu_params.get("dataset", "agedb")
    dataset_name = f"children-{dataset_name}" if age == "children" else dataset_name
    dropout_rate = float(simu_params.get("dropout", 0.0))
    batch_size = int(simu_params.get("bs", 32))
    modelweights = simu_params.get("weights", "imagenet")
    input_size = int(simu_params.get("size", 224))
    num_channels = 1 if modelweights == "custom" else 3
    model_name = simu_params.get("model", "resnet18")

    print(f"Instantiating model {model_name.upper()} with dropout rate {dropout_rate}")
    model = load_model(
        model_name=model_name,
        num_channels=num_channels,
        num_outputs=1,
        dropout_rate=dropout_rate,
    )

    state_dict = torch.load(state_dict_path, map_location=device, weights_only=True)
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]

    model.load_state_dict(state_dict)
    model.to(device)


    # Setup image transforms
    if modelweights == "imagenet":
        image_mean = [0.485, 0.456, 0.406]
        image_std = [0.229, 0.224, 0.225]
    else:
        image_mean = [0.5] * num_channels
        image_std = [0.5] * num_channels

    _, test_transform = get_transforms(image_mean=image_mean, image_std=image_std, input_size=input_size)

    # Build dataset and dataloader
    dataset = AgeDataset(
        dataset=dataset_name,
        split=args.split,
        transform=test_transform,
        num_channels=num_channels,
        display=True,
    )

    test_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Run evaluation
    print(f"Evaluating model on dataset {dataset_name} (split: {args.split}) with batch size {batch_size}...")
    criterion = torch.nn.L1Loss()
    avg_loss, targets_array, preds_array = evaluate(test_loader, model, criterion=criterion, device=device)
    child_mae, child_max_error, child_min_error = compute_child_mae(targets_array, preds_array)

    
    # Display results
    print("\n" + "=" * 50)
    print(f"EVALUATION RESULTS ({args.split.upper()} SPLIT)")
    print("=" * 50)
    print(f"Dataset             : {dataset_name}")
    print(f"Model Architecture  : {model_name.upper()}")
    print(f"Average MAE         : {avg_loss:.4f}")
    print(f"Child MAE           : {child_mae:.4f}")
    print(f"Child Max Error     : {child_max_error:.4f}")
    print(f"Child Min Error     : {child_min_error:.4f}")
    print("=" * 50)                                 

    # Generate error profile plot if requested
    if args.plot:
        plot_save_path = state_dict_path.parent / f"{args.split.lower()}_error_profile.png"
        plot_error_per_age(
            targets=targets_array,
            predictions=preds_array,
            save_path=plot_save_path,
            dataset_name=dataset_name,
            model_name=model_name,
        )                                


if __name__ == "__main__":
    main()