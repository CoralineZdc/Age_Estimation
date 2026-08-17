import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset_processing import AgeDBProcesser


def test_age_db_processer_resolves_dataset_subdirectory(tmp_path):
    dataset_root = tmp_path / "AgeDB"
    dataset_root.mkdir()
    sample_path = dataset_root / "1000_Name_1_m.jpg"
    Image.new("L", (8, 8), color=128).save(sample_path)

    output_dir = tmp_path / "output"
    output_dir.mkdir()

    processor = AgeDBProcesser("AgeDB", tmp_path, output_dir, 48, dry_run=True)
    processor.parse_dataset()

    assert len(processor.dataset) == 1
    assert processor.dataset[0][0] == "1000"
    assert processor.dataset[0][1] == "Name"
    assert processor.dataset[0][2] == "1"
