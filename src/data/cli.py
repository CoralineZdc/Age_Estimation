
from pathlib import Path
import argparse
from src.data.processing import ProcessorFactory, AgeDBProcesser, UTKFaceProcesser, IMDBWikiProcesser

def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for age estimation.")
    parser.add_argument("--dataset", type=str, default="AgeDB", choices=["all", "AgeDB", "UTKFace", "Wiki", "IMDb"], help="Dataset to prepare (default: AgeDB)")
    parser.add_argument("--size", type=int, default=224, help="Size to which images will be resized (default: 224)")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to the data directory containing AgeDB (default: ../Data/Age)")
    parser.add_argument("--output_dir", type=str, default="./data", help="Path to the output directory for processed CSVs (default: ./data)")
    parser.add_argument("--dry_run", action="store_true", help="If set, will not write files but will log actions (default: False)")
    parser.add_argument("--children", action="store_true", help="If set, will only process images of children (ages 0-16) (default: False)")
    args = parser.parse_args()
    DATA_DIR = Path(args.data_dir)
    OUTPUT_DIR = Path(args.output_dir)
    DRY_RUN = args.dry_run
    size = args.size

    DATASET_CONFIG: dict[str, ProcessorFactory] = {
        "agedb": AgeDBProcesser,
        "utkface": UTKFaceProcesser,
        "wiki": lambda **kwargs: IMDBWikiProcesser(subtype="wiki", **kwargs),
        "imdb": lambda **kwargs: IMDBWikiProcesser(subtype="imdb", **kwargs),
    }

    logs = []
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


    if args.dataset.lower() == "all":
        for name, Processer in DATASET_CONFIG.items():
            processer = Processer(name=name, data_dir=DATA_DIR, output_dir=OUTPUT_DIR, size=size, children=args.children, dry_run=DRY_RUN)
            processer.prepare()
    else:
        processer_class = DATASET_CONFIG.get(args.dataset.lower())
        if not processer_class:
            raise ValueError(f"Unknown dataset: {args.dataset}. Valid options are: {list(DATASET_CONFIG.keys())}")
        processer = processer_class(name=args.dataset, data_dir=DATA_DIR, output_dir=OUTPUT_DIR, size=size, children=args.children, dry_run=DRY_RUN)
        processer.prepare()

if __name__ == "__main__":
    main()