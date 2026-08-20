import argparse
import json
from pathlib import Path


def merge_dict(base, override):
    if not isinstance(base, dict) or not isinstance(override, dict):
        return override
    for key, value in override.items():
        if key in base and isinstance(base[key], dict):
            base[key] = merge_dict(base[key], value)
        else:
            base[key] = value
    return base


def parse_cfg(config_dir):
    parser = argparse.ArgumentParser(description="Run the CRIF Hammer simulation.")
    parser.add_argument("--config", default="Hammer")
    parser.add_argument("--seed", type=int)
    args, _ = parser.parse_known_args()

    config_dir = Path(config_dir)
    with (config_dir.parent / "default.json").open(encoding="utf-8") as file:
        config = json.load(file)
    with (config_dir / f"{args.config}.json").open(encoding="utf-8") as file:
        config = merge_dict(config, json.load(file))

    if args.seed is not None:
        config["seed"] = args.seed
    return config
