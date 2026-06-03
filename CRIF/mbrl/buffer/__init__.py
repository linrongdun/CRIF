import importlib


def get_item(name):
    classes = {"free_trend": "FreeTrend"}
    module = importlib.import_module(f"mbrl.buffer.{name}")
    return getattr(module, classes[name])
