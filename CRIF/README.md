# CRIF Hammer Simulation

This repository provides the runnable Hammer simulation for CRIF. It keeps the DPETS model-based reinforcement learning structure and integrates a minimal QC action-chunking policy for the DexRobot tactile hand environment.

## Requirements

- Linux
- Python 3.10
- NVIDIA GPU
- NVIDIA driver 525 or newer
- CUDA 12.4 compatible environment
- EGL support for headless MuJoCo rendering

Create an environment and install the Python dependencies:

```bash
python3.10 -m venv .venv
python -m pip install -r requirements.txt
```

Run the default Hammer experiment:

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl python main.py --config Hammer
```

The default configuration is stored in `cfg/Hammer.json`. Runtime outputs are written under `logs/` and ignored by Git.

## Layout

- `main.py`: runnable entry point
- `cfg/`: Hammer experiment configuration
- `mbrl/agent`, `mbrl/controller`, `mbrl/model`, `mbrl/buffer`: retained DPETS structure
- `mbrl/qchunking_main`: minimal QC integration
- `mbrl/dexhand_hammer_env.py`: Hammer tactile simulation environment
- `dexrobot_mujoco-main`: minimal MuJoCo XML assets required by the environment
- `Hammer_data`: default offline dataset


