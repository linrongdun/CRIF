import csv
import datetime
import json
import os


CONSOLE_FORMAT = (
    ("episode", "E", "int"),
    ("step", "S", "int"),
    ("episode_reward", "R", "float"),
    ("total_time", "T", "time"),
)


def make_dir(path):
    os.makedirs(path, exist_ok=True)
    run_count = 1
    while True:
        run_dir = os.path.join(path, f"run_{run_count:03d}")
        if not os.path.exists(run_dir):
            os.makedirs(run_dir)
            return run_dir
        run_count += 1


def append_csv(path, row):
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("Step", "Reward"))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


class Logger:
    def __init__(self, log_dir, config):
        self.org_dir = str(log_dir)
        self._log_dir = make_dir(self.org_dir)
        self._cfg = config
        self.csv = os.path.join(self._log_dir, "results.csv")
        self.eval_csv = os.path.join(self._log_dir, "eval_result.csv")
        with open(os.path.join(self._log_dir, "config.json"), "w", encoding="utf-8") as file:
            json.dump(config, file, indent=2)

    def log(self, metrics, category="train"):
        path = self.csv if category == "train" else self.eval_csv
        append_csv(path, {"Step": metrics["episode"], "Reward": round(float(metrics["episode_reward"]), 6)})
        self._print(metrics, category)

    def log_single(self, key, value, step, category="train", item=None):
        path = item or os.path.join(self._log_dir, f"{category}_{key}.csv")
        append_csv(path, {"Step": step, "Reward": round(float(value), 6)})

    def _print(self, metrics, category):
        pieces = [category]
        for key, label, value_type in CONSOLE_FORMAT:
            value = metrics.get(key, 0)
            if value_type == "int":
                value = f"{int(value):,}"
            elif value_type == "float":
                value = f"{float(value):.2f}"
            else:
                value = str(datetime.timedelta(seconds=int(value)))
            pieces.append(f"{label}:{value}")
        print(" ".join(pieces))
