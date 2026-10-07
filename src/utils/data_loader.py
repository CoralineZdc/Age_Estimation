"""Age Dataset module supporting single-target age regression."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.utils.parsing_utils import get_project_root


@dataclass
class DatasetStats:
    image_mean: List[float]
    image_std: List[float]
    image_size: int


class AgeDataset(Dataset):
    """Dataset for facial age regression."""

    TARGET_COLUMN = "age"

    def __init__(
        self,
        dataset: str = "agedb",
        split: str = "Train",
        num_channels: int = 3,
        transform: Optional[Callable] = None,
        split_overrides: Optional[dict[str, str]] = None,
        display: bool = True,
    ) -> None:
        super().__init__()
        if split not in {"Train", "Test", "Val"}:
            raise ValueError(f"Unknown split: {split}")

        self.dataset = dataset
        self.split = split
        self.num_channels = num_channels
        self.transform = transform
        self.display = display
        self.split_overrides = split_overrides or {}

        # Resolve CSV data path and load split
        file_path = self._resolve_data_file(split, dataset)
        df = pd.read_csv(file_path)

        if self.TARGET_COLUMN not in df.columns:
            raise ValueError(f"Target column '{self.TARGET_COLUMN}' not found in file '{file_path}'.")

        # Compute dataset stats and process dataframe in a single pass
        self.stats = self._compute_stats(df)
        self.images, self.labels = self._process_dataframe(df)


    def _resolve_data_file(self, split: str, dataset: str) -> Path:
        """
        Resolve the path to the dataset CSV file for the given split and dataset name.
        
        Args:
            split: Dataset split name ("Train", "Test", "Val").
            dataset: Dataset name (e.g., "agedb", "utkface").
        Returns:
            Path to the resolved CSV file.
        Raises:
            FileNotFoundError: If the CSV file cannot be located.
        """
        if split in self.split_overrides:
            return Path(self.split_overrides[split])

        filename = f"{split.lower()}-{dataset}.csv"
        root = get_project_root()
        candidates = [
            Path(filename),
            root / "data" / filename,
            root / filename,
        ]

        for path in candidates:
            if path.exists():
                return path.resolve()

        raise FileNotFoundError(f"Dataset split CSV not found for '{dataset}' ({split}).")


    def _compute_stats(self, df: pd.DataFrame) -> DatasetStats:
        """
        Compute spatial image size and default channel statistics.
        
        Args:
            df: DataFrame containing the dataset split.
        Returns:
            DatasetStats containing mean, std, and spatial image size.
        """
        first_pixel_str = str(df["pixels"].iloc[0]).strip()
        pixel_count = len(first_pixel_str.split())
        image_size = int(np.sqrt(pixel_count))

        return DatasetStats(
            image_mean=[0.5] * self.num_channels,
            image_std=[0.5] * self.num_channels,
            image_size=image_size,
        )


    def _process_dataframe(self, df: pd.DataFrame) -> Tuple[List[np.ndarray], torch.Tensor]:
        """
        Process the DataFrame to extract images and age targets, filtering invalid rows.

        Args:
            df: DataFrame containing the dataset split.
        Returns:
            Tuple of (list of processed image arrays, tensor of target age labels).
        """
        processed_images = []
        processed_labels = []
        expected_pixels = self.stats.image_size ** 2
        dropped_invalid = 0
        dropped_outliers = 0
        total_rows = len(df)

        for row_number, (_, row) in enumerate(df.iterrows(), start=1):
            if self.display:
                progress = row_number / total_rows
                bar = "█" * int(progress * 20) + " " * int(20 - int(progress * 20))
                print(f"Processing {self.split} Data: |{bar}| {row_number}/{total_rows} [{progress * 100:.2f}%]", end="\r")

            pixel_str = str(row["pixels"]).strip()
            if not pixel_str or pixel_str.lower() == "nan":
                dropped_invalid += 1
                continue

            try:
                pixels = np.fromstring(pixel_str, dtype=np.uint8, sep=" ")
            except ValueError:
                dropped_invalid += 1
                continue

            if len(pixels) != expected_pixels:
                dropped_invalid += 1
                continue

            label_val = float(row[self.TARGET_COLUMN])
            if not np.isfinite(label_val) or label_val < 0.0 or label_val > 100.0:
                dropped_outliers += 1
                continue

            arr_2d = pixels.reshape(self.stats.image_size, self.stats.image_size)
            arr_chan = arr_2d if self.num_channels == 1 else np.stack([arr_2d] * 3, axis=-1)

            processed_images.append(arr_chan)
            processed_labels.append(label_val)

        if self.display:
            print(" " * 80, end="\r")  # Clear line
            if dropped_invalid > 0 or dropped_outliers > 0:
                print(f"[{self.split} Warning] Dropped {dropped_invalid} invalid pixels and {dropped_outliers} age outliers (<0 or >100).")
            print(f"Finished processing {self.split} data. Total valid samples: {len(processed_images)}")

        labels_tensor = torch.tensor(processed_labels, dtype=torch.float32).unsqueeze(1)
        return processed_images, labels_tensor


    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sample from the dataset by index.

        Args:
            index: Index of the sample to retrieve.
        Returns:
            Tuple of (image tensor, label tensor).
        """
        img = Image.fromarray(self.images[index])
        if self.transform is not None:
            img = self.transform(img)
        target = self.labels[index]
        return img, target


    def __len__(self) -> int:
        return len(self.images)
