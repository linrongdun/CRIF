from pathlib import Path

from mbrl.dexhand_hammer_env import make_env_and_datasets


def make_env(config):
    project_dir = Path(__file__).resolve().parent.parent
    return make_env_and_datasets(
        train_dataset_name=project_dir / config.datasetpath,
        xml_path=project_dir / "dexrobot_mujoco-main" / "dexrobot_mujoco" / "models" / "0_dexhand021_right_scene_handcol.xml",
    )
