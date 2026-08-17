from pathlib import Path
from abc import ABC, abstractmethod
import numpy as np
from PIL import Image
import random
import os
from scipy.io import loadmat
import pandas as pd
from typing import List, Optional, Callable, Type, Union
from dataclasses import dataclass

from src.data.utils import to_uint8_image, image_to_gray_pixels

@dataclass
class Sample:
    img_id: str
    category: Optional[str]
    age: str
    pixels: str


class DatasetProcessor(ABC):
    
    def __init__(self, name: str, data_dir: Path, output_dir: Path, *, size: int, children: bool = False, train_val_test_ratios: tuple = (0.6, 0.2, 0.2), dry_run: bool = False):
        self.name = name
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.size = size
        self.children = children
        self.train_val_test_ratios = train_val_test_ratios
        self.dry_run = dry_run

        self.dataset: List[Sample] = []
        self.categories = set()
        self.logs = []


    def resolve_data_dir(self) -> Path:
        """Resolve the directory that actually contains the target dataset files."""

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory {self.data_dir} does not exist.")
        if self.data_dir.is_dir():
            direct_files = [p for p in self.data_dir.iterdir() if p.is_file()]
            if direct_files and any(p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".mat"} for p in direct_files):
                return self.data_dir

            child_dirs = [p for p in self.data_dir.iterdir() if p.is_dir()]
            if child_dirs:
                for child_dir in child_dirs:
                    if self.name.lower() in child_dir.name.lower():
                        return child_dir
                        
        raise FileNotFoundError(f"No valid dataset files found in {self.data_dir} or its immediate subdirectories.")

    def prepare(self):
        self.log_line(f"Starting dataset prepartion with data_dir={self.data_dir}, output_dir={self.output_dir}, size={self.size}, children={self.children}, train_val_test_ratios={self.train_val_test_ratios}, dry_run={self.dry_run}")
        try:
            self.data_dir = self.resolve_data_dir()
            self.parse_dataset()

            if not self.dataset:
                raise ValueError(f"No dataset samples were parsed from {self.resolve_data_dir()}")

            self.log_line(f"Parsed {len(self.dataset)} samples from {self.data_dir}. Splitting into train/val/test with ratios {self.train_val_test_ratios}.")
            self.train_val_test_split()
            self.log_line(f"Saving splits to {self.output_dir}. Dry run: {self.dry_run}")
            self.save_splits()
            self.log_line(f"Dataset preparation completed successfully. Total samples: {len(self.dataset)}. Train: {len(self.train_set)}, Val: {len(self.val_set)}, Test: {len(self.test_set)}.")
        except Exception as e:
            self.log_line(f"Error during dataset preparation: {str(e)}")
            raise

    @abstractmethod
    def parse_dataset(self):
        """Parse the dataset and prepare it for processing.
        This method should be implemented by subclasses to handle specific dataset formats and structures.
        Should define self.dataset and self.categories"""
        pass

    def train_val_test_split(self):
        train_ratio, val_ratio, test_ratio = self.train_val_test_ratios
        if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
            raise ValueError("Train, validation, and test ratios must sum to 1.")

        if not self.dataset:
            raise ValueError("Dataset not parsed. Call parse_dataset() before splitting.")

        if self.categories:
            # Ensure unique categories and shuffle them
            unique_cats = list(self.categories)
            random.shuffle(unique_cats)

            n = len(unique_cats)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)

            train_cats = set(unique_cats[:train_end])
            val_cats = set(unique_cats[train_end:val_end])
            test_cats = set(unique_cats[val_end:])

            self.train_set = [sample for sample in self.dataset if sample.category in train_cats]
            self.val_set = [sample for sample in self.dataset if sample.category in val_cats]
            self.test_set = [sample for sample in self.dataset if sample.category in test_cats]
        
        else :
            # Random split of individual samples (risk of leakage if samples share IDs)
            dataset_shuffled = self.dataset.copy()
            random.shuffle(dataset_shuffled)

            n = len(dataset_shuffled)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)

            self.train_set, self.val_set , self.test_set = dataset_shuffled[:train_end], dataset_shuffled[train_end:val_end], dataset_shuffled[val_end:]
        

    def save_splits(self):
        """Save dataset to CSV with specified columns."""
        splits = {"train": self.train_set, "val": self.val_set, "test": self.test_set}

        # Save to CSV
        for split_name, data in splits.items():
            if not data: continue

            # Convert to DataFrame and save, "cat" column is empty or None if categories are not applicable
            df = pd.DataFrame(data, columns=["id", "cat", "age", "pixels"])

            out_path = self.output_dir / f"{split_name}-{'children-' if self.children else ''}{self.name.lower()}{self.size}.csv"
            if not self.dry_run:
                df.to_csv(out_path, index=False)
            else:
                self.log_line(f"DRY-RUN: would save {len(df)} rows to {out_path}")
                continue
            self.log_line(f"Saved {len(df)} rows to {out_path}")


    def log_line(self, line: str, reset: bool = False, display: bool = True):
        if display:
            print(f"[{self.name.upper()}] {line}", end="\r" if reset else "\n")
        self.logs.append(line)


class AgeDBProcesser(DatasetProcessor):
    def parse_dataset(self):
        files = [f for f in os.listdir(self.data_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tiff'))]

        for i, filename in enumerate(files):
            try:
                # Expected format: id_cat_age_extension (e.g., 0001_01_25_001.jpg)
                parts = filename.split('_')
                if len(parts) < 3: continue

                img_id, cat, age = parts[0], parts[1], parts[2]
                if self.children and (int(age) < 0 or int(age) > 16): continue  # Skip if filtering for children
                if cat not in self.categories: self.categories.add(cat)

                img = Image.open(self.data_dir / filename).convert("L")
                pixels = image_to_gray_pixels(np.array(img), size=self.size)
                self.dataset.append(Sample(img_id=img_id, category=cat, age=age, pixels=pixels))

                self.log_line(f"|{'█'*int((i+1)/len(files)*20):<20}| Processing image {i+1}/{len(files)} [{(i+1)/len(files)*100:.1f}%]     ", reset=True)
            except Exception as e:
                self.log_line(f"Error processing {filename}: {str(e)}")


class UTKFaceProcesser(DatasetProcessor):
    def parse_dataset(self):
        files = [f for f in os.listdir(self.data_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

        for i, filename in enumerate(files):
            try:
                # Expected format: age_gender_(race_)date.jpg (e.g., 25_0_1_20170116174525125.jpg)
                parts = filename.split('_')
                if len(parts) < 3: continue

                age = parts[0]
                if self.children and (int(age) < 0 or int(age) > 16): continue  # Skip if filtering for children
                img_id = parts[3].split('.')[0]  # Use the date part as a unique identifier

                img = Image.open(self.data_dir / filename).convert("L")
                pixels = image_to_gray_pixels(np.array(img), size=self.size)

                self.dataset.append(Sample(img_id=img_id, category=None, age=age, pixels=pixels))  # No category for UTKFace
                self.log_line(f"|{'█'*int((i+1)/len(files)*20):<20}| Processing image {i+1}/{len(files)} [{(i+1)/len(files)*100:.1f}%]     ", reset=True)
            except Exception as e:
                self.log_line(f"Error processing {filename}: {str(e)}")


class IMDBWikiProcesser(DatasetProcessor):
    def __init__(self, name: str, data_dir: Path, output_dir: Path, size: int, children: bool = False, train_val_test_ratios: tuple = (0.6, 0.2, 0.2), dry_run: bool = False, subtype: str = "wiki"):
        if subtype.lower() not in ["wiki", "imdb"]:
            raise ValueError("subtype must be either 'wiki' or 'imdb'")
        self.subtype = subtype.lower()
        super().__init__(name, data_dir, output_dir, size=size, children=children, train_val_test_ratios=train_val_test_ratios, dry_run=dry_run)

    def parse_dataset(self):
        data_name = self.subtype

        mat_path = self.data_dir / f"{data_name}.mat"
        if not mat_path.exists():
            raise FileNotFoundError(f"{data_name}.mat file not found in {self.data_dir}")

        try:
            mat = loadmat(mat_path)
            data = mat[f"{data_name}"]
            photos_taken = data[0][0][1][0]
            paths = data[0][0][2][0]
            names = data[0][0][4][0]
            face_locations = data[0][0][5][0]
            face_scores1 = data[0][0][6][0]
            face_scores2 = data[0][0][7][0]
        except Exception as e:
            raise RuntimeError(f"Failed to load or parse {data_name}.mat: {str(e)}")
        for i in range(len(paths)):
            try:
                if face_scores1[i] == -np.inf or not np.isnan(face_scores2[i]): continue # Skip if no face or multiple faces detected

                full_path = paths[i][0]
                img_path = self.data_dir / full_path
                if not img_path.exists(): continue

                # Crop to face bounding box
                img = Image.open(img_path).convert("L")

                loc = face_locations[i][0]
                left, top, right, bottom = int(loc[0]), int(loc[1]), int(loc[2])+1, int(loc[3])+1
                w, h = img.size
                left, top, right, bottom = max(0, left), max(0, top), min(w, right), min(h, bottom)
                if left >= right or top >= bottom: continue  # Invalid bounding box

                crop = img.crop((left, top, right, bottom))
                pixels = image_to_gray_pixels(np.array(crop), size=self.size)

                # Extract age from photo taken and full path
                fname = os.path.basename(full_path)
                parts = fname.split('_')
                if len(parts) < 2: continue
                yob = int(parts[1 if data_name == "wiki" else 2].split('-')[0]) 
                age = photos_taken[i] - yob

                if self.children and (int(age) < 0 or int(age) > 16): continue  # Skip if filtering for children

                name = names[i][0] if names[i].size > 0 else "unknown"
                if name not in self.categories: self.categories.add(name)

                self.dataset.append(Sample(img_id=parts[0], category=name, age=str(age), pixels=pixels))
                self.log_line(f"|{'█'*int((i+1)/len(paths)*20):<20}| Processing image {i+1}/{len(paths)} [{(i+1)/len(paths)*100:.1f}%]     ", reset=True)
            except Exception as e:
                self.log_line(f"Error processing {full_path}: {str(e)}", reset=True)

ProcessorFactory = Union[Type[DatasetProcessor], Callable[..., 'DatasetProcessor']]
