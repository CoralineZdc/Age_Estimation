"""Optuna hyperparameter optimization script for Age Estimation."""

import argparse
import copy
import csv
import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, List

import optuna
import torch
from optuna.pruners import HyperbandPruner, MedianPruner, NopPruner
from optuna.samplers import TPESampler

from src.training.train import build_parser, run_training
from src.utils import (
    get_project_root,
    parse_csv_floats,
    parse_csv_ints,
    parse_csv_strings,
)

os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"


def get_explicit_cli_args(parser: argparse.ArgumentParser) -> List[str]:
    """
    Extracts explicit parameter names passed via command line.
    
    Args:
        parser: The argparse.ArgumentParser instance.

    Returns:
        A list of explicit parameter dest names.
    """
    explicit_dests = []
    for arg in sys.argv[1:]:
        for action in parser._actions:
            if any(arg == opt_str or arg.startswith(opt_str + "=") for opt_str in action.option_strings):
                if action.dest not in explicit_dests:
                    explicit_dests.append(action.dest)
                break
    return explicit_dests


def build_experiment_tag(opt: argparse.Namespace, explicit_args: List[str]) -> str:
    """
    Dynamically builds an experiment tag from explicitly passed CLI arguments.
    
    Args:
        opt: Argparse Namespace.
        explicit_args: List of explicitly specified argument dest names.

    Returns:
        A string tag for study/log naming.
    """
    ignore_keys = {"study_name", "storage", "log_dir", "resume_study", "n_trials", "optuna_seed", "pruner"}
    parts = []
    for key in explicit_args:
        if key in ignore_keys or key.startswith("range_"):
            continue

        val = getattr(opt, key, None)
        if isinstance(val, bool):
            parts.append(f"{key}" if val else f"not{key}")
        elif val is not None:
            clean_val = str(val).replace(" ", "").replace("/", "").replace("_", "").replace("\\", "")
            parts.append(f"{key}-{clean_val}")

    return f"_{'_'.join(parts)}" if parts else ""


def suggest_param(trial: optuna.trial.Trial, name: str, bounds: List[Any], param_type: str) -> Any:
    """
    Samples a hyperparameter based on type and range bounds.
    """
    suggest_funcs = {
        "log_float": trial.suggest_float,
        "linear_float": trial.suggest_float,
        "int": trial.suggest_int,
        "categorical": trial.suggest_categorical,
    }
    suggest = suggest_funcs.get(param_type)
    if suggest is None:
        raise ValueError(f"Unsupported parameter type '{param_type}' for '{name}'.")
    if len(bounds) == 1:
        return bounds[0]

    log = param_type == "log_float"
    if param_type == "categorical":
        return suggest(name, bounds)
    else:
        if len(bounds) == 2:
            return suggest(name, bounds[0], bounds[1], log=log)
        elif len(bounds) == 3:
            return suggest(name, bounds[0], bounds[1], step=bounds[2])
        else:
            raise ValueError(f"Invalid range specification for {param_type} '{name}': {bounds}.")


def setup_params(trial: optuna.trial.Trial, base_opt: argparse.Namespace, explicit_args: List[str]) -> argparse.Namespace:
    """
    Sets up hyperparameters for the trial, preserving explicitly passed CLI arguments.
    """
    opt = copy.deepcopy(base_opt)

    opt.no_model_save = True
    opt.no_checkpoint = True

    param_types = {
        "categorical": ["model", "dataset", "weights_source", "optimizer", "input_size", "criterion", "scheduler"],
        "log_float": ["head_lr", "backbone_lr", "weight_decay"],
        "linear_float": ["dropout_rate", "lr_factor"],
        "int": ["batch_size", "unfreeze_epoch", "lr_patience"],
    }

    for ptype, params in param_types.items():
        for param in params:
            if param not in explicit_args:
                bounds = list(getattr(opt, f"range_{param}", []))
                if bounds:
                    setattr(opt, param, suggest_param(trial, param, bounds, ptype))
            else:
                trial.set_user_attr(param, getattr(opt, param))

    # Adjust batch size limits per model to prevent CUDA OOM errors
    if "batch_size" not in explicit_args:
        bs_bounds = list(getattr(opt, "range_batch_size", [8, 16, 32, 64]))
        model_bs_max = {
            "mobilefacenet": 8,
            "mobilenet": 32,
            "efficientnet": 64,
            "vgg16": 32,
            "vgg19": 32,
            "resnet18": 64,
        }
        max_bs = model_bs_max.get(opt.model.lower(), 32)
        valid_bs = [b for b in bs_bounds if b <= max_bs] or bs_bounds
        opt.batch_size = suggest_param(trial, "batch_size", valid_bs, "categorical")
    else:
        trial.set_user_attr("batch_size", getattr(opt, "batch_size"))

    return opt


def objective(
    trial: optuna.trial.Trial,
    base_opt: argparse.Namespace,
    explicit_args: List[str],
    log_csv_path: Path,
) -> float:
    """
    Optuna objective function for Age MAE minimization.
    """
    opt = copy.deepcopy(base_opt)
    opt = setup_params(trial, opt, explicit_args)

    start_time = time.time()
    status = "COMPLETE"
    best_val_loss = float("inf")

    try:
        result = run_training(opt, trial=trial)
        if isinstance(result, tuple):
            best_val_loss = float(result[0])
        else:
            best_val_loss = float(result)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        status = "PRUNED (OOM)"
        raise optuna.exceptions.TrialPruned(f"Trial {trial.number} pruned due to CUDA OOM.")
    except Exception as e:
        status = f"FAILED ({str(e)})"
        print(f"[Trial {trial.number}] Encountered exception: {e}")
        raise optuna.exceptions.TrialPruned()
    finally:
        elapsed_time = round(time.time() - start_time, 2)

        file_exists = log_csv_path.exists()
        active_param_keys = [
            "model", "dataset", "input_size", "batch_size", "criterion", "weights_source", 
            "optimizer","dropout_rate", "weight_decay", "unfreeze_epoch", 
            "head_lr", "backbone_lr", "scheduler", "lr_factor", "lr_patience"]

        metric_val = round(best_val_loss, 4) if best_val_loss != float("inf") else "N/A"
        mae_val = trial.user_attrs.get("best_mae", "N/A")

        with open(log_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                header = ["trial_num", "status", "val_loss", "val_mae", "duration_sec"] + active_param_keys
                writer.writerow(header)

            param_values = [trial.params.get(k, getattr(opt, k, "N/A")) for k in active_param_keys]
            row = [trial.number, status, metric_val, mae_val, elapsed_time] + param_values
            writer.writerow(row)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return best_val_loss
    

def main() -> None:
    parser = build_parser()

    # Optuna HPO options
    parser.add_argument("--n_trials", type=int, default=150, help="Number of Optuna trials")
    parser.add_argument("--optuna_seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--study_name", type=str, default="age_estimation_optimization")
    parser.add_argument("--storage", type=str, default="sqlite:///hpo_age.db")
    parser.add_argument("--log_dir", type=str, default="./output/hpo", help="Directory to save trial logs and summaries")
    parser.add_argument("--resume_study", action="store_true", help="Resume an existing Optuna study")
    parser.add_argument("--pruner", type=str, default="median", choices=["hyperband", "median", "none"], help="Pruner type for Optuna")

    # Dynamic Range Arguments
    parser.add_argument("--range_dataset", type=parse_csv_strings, default="agedb,utkface,wiki,imdb", help="Datasets to search over")
    parser.add_argument("--range_input_size", type=parse_csv_ints, default="48,112,224", help="Input image sizes to search over")
    parser.add_argument("--range_batch_size", type=parse_csv_ints, default="8,16,32,64", help="Discrete batch sizes")
    parser.add_argument("--range_model", type=parse_csv_strings, default="vgg16,vgg19,resnet18,efficientnet,mobilenet", help="Backbone model options")
    parser.add_argument("--range_weights_source", type=parse_csv_strings, default="imagenet,custom", help="Weight source options")
    parser.add_argument("--range_unfreeze_epoch", type=parse_csv_ints, default="0,5,10,15", help="Epochs to unfreeze backbone")
    parser.add_argument("--range_head_lr", type=parse_csv_floats, default="1e-5,1e-1", help="'Min, Max' bounds for learning rate")
    parser.add_argument("--range_backbone_lr", type=parse_csv_floats, default="1e-5,1e-1", help="'Min, Max' bounds for backbone learning rate")
    parser.add_argument("--range_dropout_rate", type=parse_csv_floats, default="0.1,0.5,0.1", help="'Min, Max, Step' for dropout")
    parser.add_argument("--range_criterion", type=parse_csv_strings, default="mse,l1,huber", help="Loss function options")
    parser.add_argument("--range_optimizer", type=parse_csv_strings, default="adam,sgd,adamw", help="Optimizers to search over")
    parser.add_argument("--range_scheduler", type=parse_csv_strings, default="cosine_annealing,reduce_on_plateau", help="Learning rate scheduler options")
    parser.add_argument("--range_lr_factor", type=parse_csv_floats, default="0.1,0.5", help="Learning rate factor range")
    parser.add_argument("--range_lr_patience", type=parse_csv_ints, default="5,20", help="Scheduler patience range")
    parser.add_argument("--range_weight_decay", type=parse_csv_floats, default="0.0,0.01", help="Weight decay range")
  
    explicit_args = get_explicit_cli_args(parser)
    opt = parser.parse_args()

    Path(opt.log_dir).mkdir(parents=True, exist_ok=True)

    exp_tag = build_experiment_tag(opt, explicit_args)
    full_study_name = f"{opt.study_name}{exp_tag}"
    log_csv_path = Path(opt.log_dir) / f"{full_study_name}_trials.csv"
    summary_txt_path = Path(opt.log_dir) / f"{full_study_name}_summary.txt"

    sampler = TPESampler(seed=opt.optuna_seed)
    if opt.pruner == "hyperband":
        pruner = HyperbandPruner(
            min_resource=5,
            max_resource=getattr(opt, "epochs", 100),
            reduction_factor=3,
        )
    elif opt.pruner == "median":
        pruner = MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=10,
            interval_steps=5,
        )
    else:
        pruner = NopPruner()

    if not opt.resume_study:
        try:
            optuna.delete_study(study_name=full_study_name, storage=opt.storage)
            print(f"Deleted existing study '{full_study_name}' to start fresh.")
        except Exception:
            pass
        if log_csv_path.exists():
            log_csv_path.unlink()

    study = optuna.create_study(
        study_name=full_study_name,
        storage=opt.storage,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=opt.resume_study,
    )

    print(f"Starting Optuna Study '{full_study_name}' ({opt.n_trials} trials). Logging to: {log_csv_path}")

    try:
        study.optimize(
            lambda trial: objective(trial, opt, explicit_args, log_csv_path),
            n_trials=opt.n_trials,
            catch=(Exception,),
        )
    except KeyboardInterrupt:
        print("\nOptimization interrupted by user.")

    summary_content = (
        f"Study Name: {full_study_name}\n"
        f"Total Trials: {len(study.trials)}\n"
        f"Completed Trials: {len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])}\n"
        f"Best Loss (MAE): {study.best_value:.5f}\n"
        f"Best Hyperparameters:\n"
    )
    for key, value in study.best_params.items():
        summary_content += f"  {key}: {value}\n"

    with open(summary_txt_path, "w") as f:
        f.write(summary_content)

    print("\n" + "=" * 50)
    print("BEST TRIAL PARAMETERS")
    print("=" * 50)
    print(summary_content)
    print(f"Summary log saved to: {summary_txt_path}")
