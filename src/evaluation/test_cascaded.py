"""Evaluation script for the cascaded age estimation pipeline."""

import argparse
from pathlib import Path
import torch

from src.utils import AgeDataset, get_project_root, get_transforms
from src.evaluation.test import compute_child_mae, evaluate, plot_error_per_age
from models.cascaded import load_cascaded_pipeline



def build_parser() -> argparse.ArgumentParser:
    """Builds CLI arguments for evaluating the cascaded pipeline."""
    parser = argparse.ArgumentParser(description="Cascaded Age Estimation Pipeline Evaluation.")
    parser.add_argument("--dataset", type=str, default="agedb", help="Name of the dataset.")
    parser.add_argument("--general_path", type=str, default=None, help="Path to state dict of general model.")
    parser.add_argument("--child_path", type=str, default=None, help="Path to state dict of child model.")
    parser.add_argument("--split", type=str, default="Test", choices=["Test", "Val", "Train"], help="Dataset split.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    parser.add_argument("--plot", action="store_true", help="Generate and save error profile plot.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    device = torch.device(args.device)

    general_path = Path(args.general_path) if args.general_path else None
    child_path = Path(args.child_path) if args.child_path else None
    if general_path and not general_path.is_absolute():
        general_path = get_project_root() / "output" / general_path
    if child_path and not child_path.is_absolute():
        child_path = get_project_root() / "output" / child_path

    # Instantiate cascaded torch.nn.Module pipeline
    pipeline, simu_params = load_cascaded_pipeline(
        dataset_name=args.dataset,
        general_path=general_path,
        child_path=child_path,
        device=device,
    )

    # Re-use preprocessing, dataset, and dataloader initialization from test.py
    batch_size = int(simu_params.get("bs", 32))
    input_size = int(simu_params.get("size", 224))
    modelweights = simu_params.get("weights", "imagenet")
    num_channels = 1 if modelweights == "custom" else 3
    criterion_type = simu_params.get("loss", "l1")
    criterions = {"l1": torch.nn.L1Loss(), "mse": torch.nn.MSELoss(), "huber": torch.nn.HuberLoss()}

    if modelweights == "imagenet":
        image_mean, image_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    else:
        image_mean, image_std = [0.5] * num_channels, [0.5] * num_channels

    _, test_transform = get_transforms(image_mean=image_mean, image_std=image_std, input_size=input_size)

    dataset = AgeDataset(
        dataset=args.dataset,
        split=args.split,
        transform=test_transform,
        num_channels=num_channels,
        display=True,
    )
    test_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Evaluate the cascaded pipeline
    print(f"\nEvaluating Cascaded Pipeline on dataset {args.dataset} (split: {args.split})...")

    criterion = criterions.get(criterion_type, torch.nn.L1Loss())
    avg_mae, targets_array, preds_array = evaluate(test_loader, pipeline, criterion=criterion, device=device)
    child_mae, child_max_error, child_min_error = compute_child_mae(targets_array, preds_array)

    print("\n" + "=" * 50)
    print(f"CASCADED EVALUATION RESULTS ({args.split.upper()} SPLIT)")
    print("=" * 50)
    print(f"Dataset             : {args.dataset}")
    print(f"Average MAE        : {avg_mae:.4f}")
    print(f"Child MAE           : {child_mae:.4f}")
    print(f"Child Max Error     : {child_max_error:.4f}")
    print(f"Child Min Error     : {child_min_error:.4f}")
    print("=" * 50)

    # Generate error profile plot using plot
    if args.plot:
        plot_save_path = get_project_root() / "output" / f"cascaded_{args.dataset}_{args.split.lower()}_error_profile.png"
        plot_error_per_age(
            targets=targets_array,
            predictions=preds_array,
            save_path=plot_save_path,
            dataset_name=args.dataset,
            model_name="Cascaded_General_Child",
        )


if __name__ == "__main__":
    main()