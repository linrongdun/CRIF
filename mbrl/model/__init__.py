import importlib

def get_item(name):
    if name == "hc_model":
        dict = {
            "hc_model": "HalfCheetahModel"
        }
    elif name == "l4_model":
        dict = {
            "l4_model": "WalkerModel"
        }
    else:
        dict = {
            "nn_model": "CartpoleModel"
        }
    module = importlib.import_module("mbrl.model."+name)
    module_class = getattr(module, dict[name])
    return module_class
    