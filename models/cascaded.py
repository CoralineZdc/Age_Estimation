"""Cascaded Age Estimation module based on Antipov et al. (2016)."""

from pathlib import Path
from typing import Optional, Tuple
import torch

from src.utils import get_project_root, get_simu_params, load_model


class CascadedAgeEstimator(torch.nn.Module):
    """
    Cascaded Age Estimation module based on Antipov et al. (2016).
    Infers age with the general model first. If predicted general age < 18,
    replaces it with the age inferred by the child-specialized model.
    """
    def __init__(
        self,
        general_model: torch.nn.Module,
        child_model: torch.nn.Module,
        child_threshold: float = 18.0,
    ):
        super().__init__()
        self.general_model = general_model
        self.child_model = child_model
        self.child_threshold = child_threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gen_preds = self.general_model(x)
        child_preds = self.child_model(x)

        if gen_preds.dim() == 1:
            gen_preds = gen_preds.unsqueeze(-1)
        if child_preds.dim() == 1:
            child_preds = child_preds.unsqueeze(-1)

        return torch.where(gen_preds < self.child_threshold, child_preds, gen_preds)



def auto_find_state_dict(
    dataset_name: str,
    target_type: str = "general",
    output_dir: Optional[Path] = None,
) -> Path:
    """
    Searches output_dir using pathlib.Path for state dict files (.pth or .pt) 
    matching the given dataset and model target type (general or child).
    """
    if output_dir is None:
        output_dir = get_project_root() / "output"

    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory does not exist: {output_dir.resolve()}")

    dataset_str = dataset_name.lower()
    weights_files = list(output_dir.rglob("*.pth")) + list(output_dir.rglob("*.pt"))

    if target_type == "child":
        matches = [
            p for p in weights_files
            if "child" in p.name.lower() and (dataset_str in p.name.lower())
        ]
        if not matches:
            matches = [p for p in weights_files if "child" in p.name.lower()]
    else:
        matches = [
            p for p in weights_files
            if dataset_str in p.name.lower() and "child" not in p.name.lower()
        ]
        if not matches:
            matches = [p for p in weights_files if "child" not in p.name.lower()]

    if not matches:
        raise FileNotFoundError(
            f"Could not automatically find a '{target_type}' model state dict for dataset '{dataset_name}' in {output_dir.resolve()}"
        )

    return sorted(matches)[0]



def load_single_model(state_dict_path: Path, device: torch.device) -> Tuple[torch.nn.Module, dict]:
    """Helper function to load a model given its state dict path using test.py pipeline logic."""
    simu_params = get_simu_params(state_dict_path)
    model_name = simu_params.get("model", "resnet18")
    dropout_rate = float(simu_params.get("dropout", 0.0))
    modelweights = simu_params.get("weights", "imagenet")
    num_channels = 1 if modelweights == "custom" else 3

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
    return model, simu_params


def load_cascaded_pipeline(
    dataset_name: str = "agedb",
    general_path: Optional[Path] = None,
    child_path: Optional[Path] = None,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
) -> Tuple[CascadedAgeEstimator, dict]:
    """
    Resolves paths using pathlib, loads both models, and wraps them inside CascadedAgeEstimator.
    """
    output_dir = get_project_root() / "output"

    if general_path is None or not general_path.exists():
        general_path = auto_find_state_dict(dataset_name, target_type="general", output_dir=output_dir)
    if child_path is None or not child_path.exists():
        print(f"Child model path not provided or does not exist : {child_path}. Attempting to auto-find child model for dataset '{dataset_name}' in {output_dir.resolve()}.")
        child_path = auto_find_state_dict(dataset_name, target_type="child", output_dir=output_dir)

    print(f"Loading General Model from: {general_path.resolve()}")
    general_model, simu_params = load_single_model(general_path, device)

    print(f"Loading Child Model from  : {child_path.resolve()}")
    child_model, _ = load_single_model(child_path, device)

    pipeline = CascadedAgeEstimator(
        general_model=general_model,
        child_model=child_model,
        child_threshold=16.0,
    )
    pipeline.to(device)
    return pipeline, simu_params