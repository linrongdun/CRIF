<div align="center">

# CRIF Hammer Simulation

**Chunked Reinforcement Learning with Inertial Foresight for Dexterous Hammer Grasping**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2.3-00599C)](https://mujoco.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![JAX](https://img.shields.io/badge/JAX-0.6.0-5A67D8)](https://github.com/jax-ml/jax)

</div>

CRIF is a dexterous hammer-grasping framework that combines a probabilistic hammer-pose predictor with Q-Chunking. The policy controls the tactile DexRobot hand in MuJoCo while the robot arm follows a predefined disturbance trajectory.

## Method

- A five-network probabilistic ensemble predicts the hammer's 7D pose from robot proprioception and tactile feedback.
- The predicted pose augments the policy observation.
- ACFQL generates a five-step action chunk for smoother and more sample-efficient control.
- The reward encourages orientation alignment and useful tactile contact while penalizing excessive pressure.

The released environment uses a 69-dimensional observation, a 16-dimensional hand action, and a 300-step episode.

## Simulation Results

![Simulation learning curves for CRIF and baselines](docs/assets/readme/simulation-learning-curves.png)

In the reported simulation experiments, CRIF learns the task within 3,000 interaction steps and reaches the 3,000-step performance of QC in approximately 900 steps. It is compared with QC, TD7, CrossQ, SAC, and PPO over five independent trials.

![CRIF and TD7 simulation rollout](docs/assets/readme/simulation-rollout.png)

CRIF maintains distributed multi-finger contact and low pose-prediction uncertainty during arm motion. In the comparison rollout, TD7 loses tactile contact and the hammer slips during the disturbance phase.

## Installation

Requirements: Linux, Python 3.10, an NVIDIA GPU, CUDA 12.4, and EGL support.

```bash
git clone https://github.com/linrongdun/CRIF.git
cd CRIF

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl python main.py --config Hammer
```

Configuration is stored in [`cfg/Hammer.json`](cfg/Hammer.json). Results and checkpoints are written to `logs/Hammer/run_*/`.

## Repository Structure

```text
CRIF/
├── main.py                    # Entry point
├── cfg/Hammer.json            # Experiment configuration
├── Hammer_data/               # Offline transition dataset
├── mbrl/
│   ├── dexhand_hammer_env.py  # MuJoCo tactile Hammer environment
│   ├── agent/                 # Hammer-pose predictor
│   ├── model/                 # Probabilistic PyTorch ensemble
│   └── qchunking_main/         # JAX/Flax action-chunking policy
└── dexrobot_mujoco-main/       # Robot model and simulation assets
```

## Citation

```bibtex
@article{lin2026crif,
  title  = {Disturbance-Robust Dexterous Hammer Grasping via Chunked Reinforcement Learning with Inertial Foresight},
  author = {Lin, Rongdun and Huang, Wenjun and Cui, Yunduan and Yu, Xuefeng},
  year   = {2026},
  note   = {Manuscript}
}
```

## Acknowledgements

The QC integration is adapted from [Reinforcement Learning with Action Chunking](https://github.com/ColinQiyangLi/qc). DexRobot simulation assets retain their upstream licenses under [`dexrobot_mujoco-main/`](dexrobot_mujoco-main/).
