import importlib

def get_item(name):
    classes = {"dpetsAlpha_IMU_multistep_state_only_v2": "DPETS"}
    module = importlib.import_module("mbrl.agent."+name)
    module_class = getattr(module, classes[name])
    return module_class
