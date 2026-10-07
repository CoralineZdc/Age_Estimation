"""Training execution module featuring an encapsulated Trainer class for Age Estimation."""

import argparse
import csv
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import optuna
import torch
import torch.nn as nn

from src.evaluation.test import evaluate
from src.utils import (
    AgeDataset,
    get_parameter_groups,
    get_transforms,
    load_model,
    load_pretrained_weights,
    set_backbone_trainable,
    set_seed,
)


class Trainer:
    """Encapsulates execution state, optimization loop, and metric logging for age estimation."""

    def __init__(
        self, opt: argparse.Namespace, trial: Optional[optuna.trial.Trial] = None
    ) -> None:
        self.opt = opt
        self.trial = trial
        self.is_optuna = trial is not None
        self.display = not self.is_optuna
        self.device = torch.device("cuda" if torch.cuda.is_available() and opt.device == "cuda" else "cpu")
        self.num_channels = 1 if opt.pretrained and opt.weights_source == "custom" else 3

        set_seed(opt.seed)
        if self.display:
            self._setup_logging()
        self._setup_dataloaders()
        self._setup_model()
        self._setup_optimization()

    
    def _setup_dataloaders(self) -> None:
        """Sets up training and validation dataloaders based on input parameters and transformations."""
        image_mean = [0.485, 0.456, 0.406] if self.opt.weights_source == "imagenet" else [0.5] * self.num_channels
        image_std = [0.229, 0.224, 0.225] if self.opt.weights_source == "imagenet" else [0.5] * self.num_channels

        train_tf, val_tf = get_transforms(
            image_mean=image_mean,
            image_std=image_std,
            input_size=self.opt.input_size,
            data_augmentation=self.opt.data_augmentation,
            num_channels=self.num_channels,
        )

        train_ds = AgeDataset(dataset=self.opt.dataset, split="Train", transform=train_tf, display=self.display)
        val_ds = AgeDataset(dataset=self.opt.dataset, split="Val", transform=val_tf, display=self.display)

        self.train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=self.opt.batch_size, shuffle=True, num_workers=self.opt.num_workers
        )
        self.val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=self.opt.batch_size, shuffle=False, num_workers=self.opt.num_workers
        )

    def _setup_model(self) -> None:
        """Instantiates the model architecture, loads weights, and transfers model to target device."""
        if self.opt.resume:
            state_dict_path = Path(self.opt.output_dir) / self._setup_folder_name() / "best_model_state.pth"
            if state_dict_path.exists():
                print(f"Resuming training from checkpoint: {state_dict_path}")
                self.model = torch.load(state_dict_path, map_location=self.device)
                return
            else:
                print(f"Checkpoint not found at {state_dict_path}. Starting fresh.")

        self.model = load_model(
            model_name=self.opt.model,
            num_channels=self.num_channels,
            num_outputs=1,
            dropout_rate=self.opt.dropout_rate,
            freezed=self.opt.freezed,
            display=self.display,
        )
        if self.opt.pretrained:
            self.model, _ = load_pretrained_weights(
                model=self.model,
                model_name=self.opt.model,
                weights_source=self.opt.weights_source,
                display=self.display,
            )

        self.model.to(self.device)


    def _setup_optimization(self) -> None:
        """Configures optimizer, loss criterion, AMP scaler, and LR scheduler."""
        groups = get_parameter_groups(self.model, self.opt.head_lr, self.opt.backbone_lr, self.opt.weight_decay)
        opts = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
        criterions = {"l1": nn.L1Loss, "mse": nn.MSELoss, "huber": nn.HuberLoss}
        self.optimizer = opts[self.opt.optimizer.lower()](groups)

        if self.opt.criterion not in criterions:
            raise ValueError(f"Unsupported criterion: {self.opt.criterion}. Supported: {list(criterions.keys())}")
        self.criterion = criterions[self.opt.criterion]()

        self.scaler = torch.amp.GradScaler("cuda", enabled=self.opt.use_amp and self.device.type == "cuda")

        if self.opt.scheduler == "reduce_on_plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=self.opt.lr_factor, patience=self.opt.lr_patience
            )
        else:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.opt.epochs)


    def _setup_folder_name(self) -> str:
        """Constructs a descriptive output folder path based on experiment options."""
        freeze_str = f"_unfreeze-{self.opt.unfreeze_epoch}" if self.opt.freezed else "_freezed-False"
        folder_name = (
            f"{self.opt.model}/"
            f"seed-{self.opt.seed}_"
            f"dataset-{self.opt.dataset}_"
            f"size-{self.opt.input_size}_"
            f"weights-{self.opt.weights_source}_"
            f"{freeze_str.lstrip('_')}_"
            f"criterion-{self.opt.criterion}_"
            f"opt-{self.opt.optimizer}_"
            f"headlr-{self.opt.head_lr:.5f}_"
            f"backbonelr-{self.opt.backbone_lr:.5f}_"
            f"decay-{self.opt.weight_decay:.1e}_"
            f"bs-{self.opt.batch_size}_"
            f"dropout-{self.opt.dropout_rate:.2f}_"
            f"aug-{self.opt.data_augmentation}_"
            f"scheduler-{''.join(self.opt.scheduler.split('_'))}"
        )
        return folder_name

    def _setup_logging(self) -> None:
        """Initializes the CSV log file and creates required directories."""
        folder_name = self._setup_folder_name()
        self.log_path = Path(self.opt.output_dir) / folder_name
        self.log_path.mkdir(parents=True, exist_ok=True)
        print(f"\nLogs and checkpoints will be saved to: {self.log_path}")

        log_file = self.log_path / "log.csv"
        if log_file.exists() and self.opt.resume:
            print(f"Resuming logging to existing file: {log_file}")
            return

        header = ["epoch", "train_loss", "train_mae", "val_loss", "val_mae"]
        with open(log_file, "w", newline="") as f:
            csv.writer(f).writerow(header)


    def _log_metrics(
        self,
        epoch: int,
        train_loss: float,
        train_mae: float,
        val_loss: float,
        val_mae: float,
    ) -> None:
        """Appends metrics from the current epoch into the CSV log file."""
        log_file = self.log_path / "log.csv"
        row = [
            epoch,
            train_loss,
            train_mae,
            val_loss,
            val_mae,
        ]
        with open(log_file, "a", newline="") as f:
            csv.writer(f).writerow(row)


    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """Runs a single training epoch and returns average loss alongside metrics."""
        self.model.train()
        total_loss = 0.0
        all_preds, all_targets = [], []
        num_batches = len(self.train_loader)

        if self.display:
            head_lr = self.optimizer.param_groups[0]["lr"]
            backbone_lr = self.optimizer.param_groups[1]["lr"] if len(self.optimizer.param_groups) > 1 else head_lr
            print(f"\nEpoch: {epoch} | Head LR: {head_lr:.6f} | Backbone LR: {backbone_lr:.6f}")

        for batch_id, (inputs, targets) in enumerate(self.train_loader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            if targets.dim() == 1:
                targets = targets.unsqueeze(1)

            self.optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=self.opt.use_amp and self.device.type == "cuda"):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

            self.scaler.scale(loss).backward()

            if self.opt.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.opt.max_grad_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            all_preds.append(outputs.detach().cpu())
            all_targets.append(targets.detach().cpu())

            if self.display:
                progress = (batch_id + 1) / num_batches
                bar = "█" * int(progress * 20) + " " * int(20 - int(progress * 20))
                print(f"Training: |{bar}| {progress * 100:.2f}% [{batch_id + 1}/{num_batches}]", end="\r")

        if self.display:
            print(" " * 80, end="\r")

        avg_loss = total_loss / max(num_batches, 1)
        mae = torch.mean(torch.abs(torch.cat(all_preds) - torch.cat(all_targets))).item()
        return avg_loss, mae


    def run(self) -> Tuple[float, float]:
        """Runs the complete training loop, evaluation, early stopping, and Optuna pruning."""
        if self.display:
            print(f"\nStarting Age Model Training: {self.opt.model} on {self.opt.dataset}")
            print(f"Device: {self.device} | Batch Size: {self.opt.batch_size} | Epochs: {self.opt.epochs}")

        best_val_loss = float("inf")
        best_mae = float("inf")
        early_stop_counter = 0

        for epoch in range(self.opt.epochs):
            if self.opt.freezed and self.opt.unfreeze_epoch >= 0 and epoch == self.opt.unfreeze_epoch:
                if self.display:
                    print(f"\n>>> Epoch {epoch}: Unfreezing backbone layers for fine-tuning <<<")
                set_backbone_trainable(self.model, trainable=True)


            train_loss, train_mae = self.train_epoch(epoch)
            val_loss, val_mae, _, _ = evaluate(self.val_loader, self.model, criterion=self.criterion, device=self.device, display=self.display)
            val_loss = float(val_loss.item() if hasattr(val_loss, "item") else val_loss)

            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_mae = val_mae
                early_stop_counter = 0
                if not self.opt.no_model_save:
                    torch.save(self.model.state_dict(), self.log_path / "best_model_state.pth")
            else:
                early_stop_counter += 1

            if self.display:
                print(f"Train Loss: {train_loss:.4f} | MAE: {train_mae:.2f}")
                print(f"Val Loss:   {val_loss:.4f} | MAE: {val_mae:.2f}")
                self._log_metrics(epoch, train_loss, train_mae, val_loss, val_mae)
            else:
                print(
                    f"[Trial {self.trial.number} | Epoch {epoch}] Train Loss: {train_loss:6.4f} -> MAE: {train_mae:5.2f}"
                    f" | Val Loss: {val_loss:6.4f} -> MAE: {val_mae:5.2f}",
                    end="\r",
                )

            if early_stop_counter >= self.opt.early_stopping_patience:
                if self.display:
                    print(f"\n>>> Early stopping at epoch {epoch} <<<")
                break

            if self.is_optuna:
                self.trial.report(val_loss, step=epoch)
                self.trial.set_user_attr("best_mae", best_mae)
                if self.trial.should_prune():
                    print(" " * 150, end="\r")
                    raise optuna.exceptions.TrialPruned()

        return best_val_loss, best_mae


def run_training(opt: argparse.Namespace, trial: Optional[optuna.trial.Trial] = None):
    """Initializes and runs the Age Estimation Trainer."""
    trainer = Trainer(opt, trial)
    return trainer.run()


def build_parser():
    parser = argparse.ArgumentParser()
    # Execution parameters 
    parser.add_argument("--output_dir", type=str, default="./output", help="Directory to save checkpoints and logs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    parser.add_argument("--resume", action="store_true", help="Resume training from previous state")
    parser.add_argument("--no_model_save", action="store_true", help="Disable model saving")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of workers for data loading (default: 4)")
    parser.add_argument("--use_amp", action="store_true", default=True, help="Enable Automatic Mixed Precision (AMP)")
    parser.add_argument("--early_stopping_patience", type=int, default=20, help="Number of epochs to wait for improvement before early stopping")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs to train (default: 100)")

    # Dataset parameters
    parser.add_argument("--dataset", type=str, default="agedb", choices=["agedb", "utkface", "imdb", "wiki"], help="Dataset name (default: agedb)")
    parser.add_argument("--input_size", type=int, default=224, help="Input size for the images (default: 224)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training (default: 32)")

    # Model parameters
    parser.add_argument("--model", type=str, default="vgg16", choices=["vgg11", "vgg13", "vgg16", "vgg19", "resnet18", "resnet34", "resnet50", "efficientnet", "mobilenet", "mobilefacenet"], help="Model architecture to use (default: vgg16)")
    parser.add_argument("--pretrained", action="store_true", help="Use pretrained weights for the model")
    parser.add_argument("--weights_source", type=str, default="imagenet", choices=["imagenet", "custom"], help="Source of pretrained weights (default: imagenet)")
    parser.add_argument("--freezed", action="store_true", help="Freeze the convolutional layers of the model")
    parser.add_argument("--unfreeze_epoch", type=int, default=0, help="Epoch to unfreeze backbone (-1 disables mid-training unfreeze)")
    parser.add_argument("--head_lr", type=float, default=1e-3, help="Learning rate for model head")
    parser.add_argument("--backbone_lr", type=float, default=1e-4, help="Learning rate for backbone parameters")
    parser.add_argument("--dropout_rate", type=float, default=0.5, help="Dropout rate for the model head")

    # Learning parameters
    parser.add_argument("--criterion", type=str, default="l1", choices=["l1", "mse", "huber"], help="Loss criterion to use (default: l1)")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd", "adamw"], help="Optimizer to use (default: adam)")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Max gradient norm clipping (0 to disable)")    
    
    # Scheduler parameters
    parser.add_argument("--scheduler", type=str, default="cosine_annealing", choices=["cosine_annealing", "reduce_on_plateau"], help="Learning rate scheduler to use (default: cosine)")
    parser.add_argument("--lr_factor", type=float, default=0.1, help="Factor by which to reduce learning rate (default: 0.1)")
    parser.add_argument("--lr_patience", type=int, default=10, help="Number of epochs to wait for improvement before reducing learning rate (default: 10)")
    
    # Regularization parameters
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay regularization")
    parser.add_argument("--data_augmentation", action="store_true", help="Apply data augmentation")

    return parser


def main():
    """CLI entry point for the age estimation training script."""
    parser = build_parser()
    opt = parser.parse_args()
    run_training(opt)

if __name__ == "__main__":
    main()
