from pathlib import Path
from typing import Any, Optional, Dict


def get_project_root() -> Path:
    """Returns the absolute root directory of the project."""
    return Path(__file__).resolve().parents[2]


def parse_csv_floats(value):
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def parse_csv_ints(value):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_csv_strings(value):
    strings_list = [x.strip() for x in value.split(",") if x.strip()]
    if strings_list == [""]:
        return []
    return strings_list


def parse_csv_bool_tuples(value):
    result = []
    for item in value.split(";"):
        item = item.strip("(").strip(")")
        if not item:
            continue
        parts = item.split(",")
        if len(parts) != 2:
            raise ValueError(f"Invalid format for boolean tuple: {item}")
        parts = [bool(int(x.strip())) for x in parts]
        result.append(tuple(parts))
    return result


def get_simu_params(state_dict_path: Path) -> dict[str, Any]:
    """
    Extracts simulation parameters from the directory name of the state_dict_path.
    
    Args:
        state_dict_path: Path to the state dict file.
    Returns:
        Dictionary of simulation parameters extracted from the directory name.
    """
    dir_name = state_dict_path.parent.name
    params = {}
    for param in dir_name.split("_"):
        if "-" in param:
            key, value = param.split("-", 1)
            params[key] = value
        else:
            idx = next((i for i, c in enumerate(param) if c.isdigit()), len(param))
            key, value = param[:idx], param[idx:]
            if key:
                params[key] = value
    params["model"] = state_dict_path.parent.parent.name
    return params