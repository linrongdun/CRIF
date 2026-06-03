import importlib

def get_item(name):
    module = importlib.import_module("mbrl.controller."+name)
    module_class = getattr(module, name)
    return module_class