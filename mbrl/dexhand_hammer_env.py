import os
from typing import Optional, Tuple, Dict, Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer  
import torch
class DexHandHammerEnv(gym.Env):
    """
    灵巧手抓锤子的强化学习环境（基于 MuJoCo）。

    奖励（当前设计）：
    - ori_reward_raw : 锤子四元数和机械臂末端(hand_base)四元数的相似度 |dot(q_hammer, q_ee)| ∈ [0,1]
    - contact_term   : 基于触觉强度的“接触权重” ∈ [0,1]（没接触≈0，适中接触≈1）
    - ori_reward     : 有效姿态奖励 = ori_reward_raw * contact_term
    - touch_penalty  : 触觉惩罚 = tactile_penalty_scale * max(0, tactile_mean_abs - contact_safe)
    - total_reward   : ori_reward - touch_penalty

    关键点：如果手没碰到锤子（触觉≈0），即使四元数完全相同，contact_term≈0，
            姿态奖励≈0，从而避免“没抓住但奖励很高”的情况。

    步数与机械臂调度：
    - reset 内部先“预热仿真”约 warmup_time 秒（默认 3s），外部看不到，不计入 step；
    - 对外 step() 一共 max_episode_steps=200 步；
    - 对外 step 计数从 1 开始：
        * 第 1 个机械臂关节 (arm_actuator_ids[0]):
              1～99 步: 0
              100～130 步: 0 线性到 joint1_target（默认 -0.9）
              130 之后: 保持 joint1_target
        * 第 2 个机械臂关节 (arm_actuator_ids[1]):
              1～129 步: 0
              130～180 步: 0 线性到 joint2_target（默认 2.2）
              180 之后: 保持 joint2_target

    动作设计（重要）：
    - action 直接是手指执行器的 ctrl 值（例如 0～1.3），不做归一化，只 clip 到 ctrlrange；
    - 只控制手执行器索引 [6:22) 这一段（hand_actuator_ids[6:22]）：
        * 这部分是 RL 的 action；
        * 其他 hand 执行器 ctrl 固定为 0，不参与学习。
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        xml_path: str = "0_dexhand021_right_scene_handcol.xml",
        frame_skip: int = 16,
        render_mode: Optional[str] = None,
        
        tactile_penalty_scale: float = 0.1,
        success_angle_threshold: float = 0.15,
        
        max_episode_steps: int = 300,      
        warmup_time: float = 1.0,          
        
        joint1_target: float = -0.9,       
        joint2_target: float = 2.2,        
    ) -> None:
        super().__init__()

        self.frame_skip = frame_skip
        self.render_mode = render_mode
        if render_mode not in (None, "rgb_array", "human"):
            raise ValueError("render_mode 必须是 None / 'rgb_array' / 'human'")

        
        if not os.path.isfile(xml_path):
            raise FileNotFoundError(f"找不到 XML 文件: {xml_path}")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)


        self.cam_name = "cam_neg_y"
        self.camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, self.cam_name)

        
        
        
        
        
        
        
        
        
        
        
        
        
        
        
        self.renderer: Optional[mujoco.Renderer] = None
        self.viewer = None  

        self._last_reward: float = 0.0
        self._last_info: Dict[str, Any] = {}

        
        self.arm_actuator_ids = []
        self.hand_actuator_ids = []
        for act_id in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_id)
            if name is None:
                continue
            if name.startswith("act_r_a_joint"):
                self.arm_actuator_ids.append(act_id)
            elif name.startswith("act_r_f_joint"):
                self.hand_actuator_ids.append(act_id)

        self.arm_actuator_ids = np.asarray(self.arm_actuator_ids, dtype=int)
        self.hand_actuator_ids = np.asarray(self.hand_actuator_ids, dtype=int)

        if self.arm_actuator_ids.size != 6:
            raise RuntimeError(
                f"预期有 6 个机械臂执行器，实际找到 {self.arm_actuator_ids.size} 个"
            )
        if self.hand_actuator_ids.size == 0:
            raise RuntimeError("没有找到任何灵巧手执行器（'act_r_f_joint*'）")

        
        self.arm_joint1_actuator_id = self.arm_actuator_ids[0]
        self.arm_joint2_actuator_id = self.arm_actuator_ids[1]

        
        controlled_start = 0   
        controlled_end = 16    
        if self.hand_actuator_ids.size < controlled_end:
            raise RuntimeError(
                f"手执行器个数为 {self.hand_actuator_ids.size}，不足以切片 [6:22)，"
                f"请检查 XML 或修改切片范围。"
            )
        self.ctrl_hand_actuator_ids = self.hand_actuator_ids[controlled_start:controlled_end]

        
        hand_ctrlrange = self.model.actuator_ctrlrange[self.ctrl_hand_actuator_ids]
        hand_low = hand_ctrlrange[:, 0].astype(np.float32)
        hand_high = hand_ctrlrange[:, 1].astype(np.float32)
        self.n_actions = int(self.ctrl_hand_actuator_ids.size)
        self.action_space = spaces.Box(
            low=hand_low,
            high=hand_high,
            shape=(self.n_actions,),
            dtype=np.float32,
        )
        self.action_dim = self.n_actions

        
        
        self.action_extra_max = np.full(self.n_actions, np.inf, dtype=np.float32)
        
        idx_max1 = [5, 6, 8, 9, 12, 13, 14, 15]
        for i in idx_max1:
            if 0 <= i < self.n_actions:
                self.action_extra_max[i] = 1.0
            else:
                print(f"[WARN] action_extra_max: 索引 {i} 超出动作维度 {self.n_actions}")
        
        i_half = 11
        if 0 <= i_half < self.n_actions:
            self.action_extra_max[i_half] = 0.5
        else:
            print(f"[WARN] action_extra_max: 索引 {i_half} 超出动作维度 {self.n_actions}")



        
        
        self.touch_sensor_names = [f"touch_r_f_link{i}_pad" for i in range(1, 6)]
        
        self.user_tactile_sensor_names = [f"TS-F-A-{i}" for i in range(1, 6)]

        
        self.pad_sensor_ids = []
        self.ts_sensor_ids = []
        for i in range(1, 6):
            t_name = f"touch_r_f_link{i}_pad"
            u_name = f"TS-F-A-{i}"

            try:
                sid_t = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_SENSOR, t_name
                )
            except Exception:
                sid_t = -1
            try:
                sid_u = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_SENSOR, u_name
                )
            except Exception:
                sid_u = -1

            if sid_t == -1 or sid_u == -1:
                print(f"[WARN] 第 {i} 根手指的触觉传感器缺失：{t_name} 或 {u_name}")
            self.pad_sensor_ids.append(sid_t)
            self.ts_sensor_ids.append(sid_u)

        self.pad_sensor_ids = np.asarray(self.pad_sensor_ids, dtype=int)
        self.ts_sensor_ids = np.asarray(self.ts_sensor_ids, dtype=int)

        
        self.hammer_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "hammer"
        )
        self.ee_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "hand_base"
        )
        if self.hammer_body_id < 0:
            raise RuntimeError("找不到 body 'hammer'")
        if self.ee_body_id < 0:
            raise RuntimeError("找不到 body 'hand_base'")

        
        self.tactile_penalty_scale = float(tactile_penalty_scale)
        self.success_angle_threshold = float(success_angle_threshold)

        
        self.max_episode_steps = int(max_episode_steps)

        
        self.warmup_time = float(warmup_time)
        self.dt = float(self.model.opt.timestep)  
        self.reset_warmup_steps = max(1, int(self.warmup_time / self.dt))

        
        self.j1_start_step = 200
        self.j1_end_step = 230
        self.j1_start_val = 0.0
        self.j1_end_val = float(joint1_target)

        
        self.j2_start_step = 230
        self.j2_end_step = 280
        self.j2_start_val = 0.0
        self.j2_end_val = float(joint2_target)

        
        self._step_count = 0

        
        obs_example = self._get_obs()
        obs_dim = obs_example.shape[0]
        high = np.inf * np.ones(obs_dim, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

    
    
    

    def _scheduled_arm_ctrl(self, step_idx: int) -> Tuple[float, float]:
        """
        根据对外步数 step_idx（从 1 开始）计算：
        - 第 1 关节的目标值
        - 第 2 关节的目标值
        其它 arm 关节保持 0。
        """
        
        if step_idx < self.j1_start_step:
            j1 = self.j1_start_val
        elif self.j1_start_step <= step_idx <= self.j1_end_step:
            total = max(1, self.j1_end_step - self.j1_start_step)
            phase = (step_idx - self.j1_start_step) / total
            phase = float(np.clip(phase, 0.0, 1.0))
            j1 = self.j1_start_val + phase * (self.j1_end_val - self.j1_start_val)
        else:  
            j1 = self.j1_end_val

        
        if step_idx < self.j2_start_step:
            j2 = self.j2_start_val
        elif self.j2_start_step <= step_idx <= self.j2_end_step:
            total = max(1, self.j2_end_step - self.j2_start_step)
            phase = (step_idx - self.j2_start_step) / total
            phase = float(np.clip(phase, 0.0, 1.0))
            j2 = self.j2_start_val + phase * (self.j2_end_val - self.j2_start_val)
        else:  
            j2 = self.j2_end_val

        return j1, j2

    def _apply_arm_schedule_ctrl(self) -> None:
        """
        根据当前对外步数 self._step_count（从 1 开始）给 arm 写 ctrl：
        - 第 1、2 关节按上面的时间表；
        - 其他 arm 执行器为 0。
        在 reset 预热期间 _step_count=0，此时两个关节都为 0。
        """
        
        self.data.ctrl[self.arm_actuator_ids] = 0.0

        s = self._step_count  
        if s <= 0:
            
            return

        j1, j2 = self._scheduled_arm_ctrl(s)
        self.data.ctrl[self.arm_joint1_actuator_id] = j1
        self.data.ctrl[self.arm_joint2_actuator_id] = j2

    def _apply_action(self, action: np.ndarray) -> None:
        """
        手指动作直接作为执行器 ctrl 值（真实角度），只 clip 到 ctrlrange。
        机械臂由内部时间表控制，不受 action 影响。

        这里注意：
        - 只把 action 写到 ctrl_hand_actuator_ids 对应的执行器；
        - 其他 hand_actuator_ids 对应的执行器 ctrl 固定为 0。
        """
        action = action.astype(np.float64)

        
        self._apply_arm_schedule_ctrl()

        
        uncontrolled_mask = np.isin(
            self.hand_actuator_ids, self.ctrl_hand_actuator_ids, invert=True
        )
        uncontrolled_ids = self.hand_actuator_ids[uncontrolled_mask]
        self.data.ctrl[uncontrolled_ids] = 0.0

        
        
        
        
        
        

        
        ctrlrange = self.model.actuator_ctrlrange[self.ctrl_hand_actuator_ids]
        ctrl_low = ctrlrange[:, 0]
        ctrl_high = ctrlrange[:, 1]
        
        ctrl_target = np.clip(action, ctrl_low, ctrl_high)
        
        if hasattr(self, "action_extra_max"):
            ctrl_target = np.minimum(ctrl_target, self.action_extra_max)
        self.data.ctrl[self.ctrl_hand_actuator_ids] = ctrl_target


    def _get_tactile_vector(self) -> np.ndarray:
        """
        触觉向量（每根手指 2 个值，共 10 维）：

        对于第 i 根手指（i=1..5）：
            - pad_i : 对应 touch_r_f_link{i}_pad 的触摸力（1 维标量）
            - mean_i: 对应 TS-F-A-{i} 这条 11 维触觉阵列的绝对值平均

        最终拼接顺序：
            tactile = [
                pad_1, mean_1,
                pad_2, mean_2,
                pad_3, mean_3,
                pad_4, mean_4,
                pad_5, mean_5
            ]
        """
        vals = []
        for i in range(5):
            sid_t = self.pad_sensor_ids[i]
            sid_u = self.ts_sensor_ids[i]

            
            if sid_t >= 0:
                adr_t = self.model.sensor_adr[sid_t]
                dim_t = self.model.sensor_dim[sid_t]  
                pad_val = float(self.data.sensordata[adr_t: adr_t + dim_t][0])
            else:
                pad_val = 0.0

            
            if sid_u >= 0:
                adr_u = self.model.sensor_adr[sid_u]
                dim_u = self.model.sensor_dim[sid_u]  
                arr = self.data.sensordata[adr_u: adr_u + dim_u]
                arr_mean = float(np.mean(np.abs(arr)))
            else:
                arr_mean = 0.0

            vals.extend([pad_val, arr_mean])

        return np.asarray(vals, dtype=np.float64)

    def _quat_diff_angle(self, q1: np.ndarray, q2: np.ndarray) -> float:
        """计算两个 MuJoCo 四元数之间的夹角（弧度），用于 info 和成功判定。"""
        q1 = q1 / np.linalg.norm(q1)
        q2 = q2 / np.linalg.norm(q2)
        dot = float(np.clip(np.dot(q1, q2), -1.0, 1.0))
        theta = 2.0 * np.arccos(abs(dot))
        return float(theta)

    def _get_obs(self) -> np.ndarray:
        """
        # 机械臂 6 个关节
        qpos[ 0] : r_a_joint1  角度
        qpos[ 1] : r_a_joint2  角度
        qpos[ 2] : r_a_joint3  角度
        qpos[ 3] : r_a_joint4  角度
        qpos[ 4] : r_a_joint5  角度
        qpos[ 5] : r_a_joint6  角度
        # 手指1 : 4个关节
        qpos[ 6] : r_f_joint1_1  角度
        qpos[ 7] : r_f_joint1_2  角度
        qpos[ 8] : r_f_joint1_3  角度
        qpos[ 9] : r_f_joint1_4  角度
        # 手指2
        qpos[10] : r_f_joint2_1  角度
        qpos[11] : r_f_joint2_2  角度
        qpos[12] : r_f_joint2_3  角度
        qpos[13] : r_f_joint2_4  角度
        # 手指3
        qpos[14] : r_f_joint3_1  角度
        qpos[15] : r_f_joint3_2  角度
        qpos[16] : r_f_joint3_3  角度
        qpos[17] : r_f_joint3_4  角度
        # 手指4
        qpos[18] : r_f_joint4_1  角度
        qpos[19] : r_f_joint4_2  角度
        qpos[20] : r_f_joint4_3  角度
        qpos[21] : r_f_joint4_4  角度
        # 手指5
        qpos[22] : r_f_joint5_1  角度
        qpos[23] : r_f_joint5_2  角度
        qpos[24] : r_f_joint5_3  角度
        qpos[25] : r_f_joint5_4  角度
        # 锤子 hammer_joint 的 free 关节（世界坐标）
        qpos[26] : hammer 的 x 位置
        qpos[27] : hammer 的 y 位置
        qpos[28] : hammer 的 z 位置
        qpos[29] : hammer 的四元数 qw
        qpos[30] : hammer 的四元数 qx
        qpos[31] : hammer 的四元数 qy
        qpos[32] : hammer 的四元数 qz


        qvel[ 0] : r_a_joint1  角速度
        qvel[ 1] : r_a_joint2  角速度
        qvel[ 2] : r_a_joint3  角速度
        qvel[ 3] : r_a_joint4  角速度
        qvel[ 4] : r_a_joint5  角速度
        qvel[ 5] : r_a_joint6  角速度
        # 手指1：4个关节角速度
        qvel[ 6] : r_f_joint1_1  角速度
        qvel[ 7] : r_f_joint1_2  角速度
        qvel[ 8] : r_f_joint1_3  角速度
        qvel[ 9] : r_f_joint1_4  角速度
        # 手指2
        qvel[10] : r_f_joint2_1  角速度
        qvel[11] : r_f_joint2_2  角速度
        qvel[12] : r_f_joint2_3  角速度
        qvel[13] : r_f_joint2_4  角速度
        # 手指3
        qvel[14] : r_f_joint3_1  角速度
        qvel[15] : r_f_joint3_2  角速度
        qvel[16] : r_f_joint3_3  角速度
        qvel[17] : r_f_joint3_4  角速度
        # 手指4
        qvel[18] : r_f_joint4_1  角速度
        qvel[19] : r_f_joint4_2  角速度
        qvel[20] : r_f_joint4_3  角速度
        qvel[21] : r_f_joint4_4  角速度
        # 手指5
        qvel[22] : r_f_joint5_1  角速度
        qvel[23] : r_f_joint5_2  角速度
        qvel[24] : r_f_joint5_3  角速度
        qvel[25] : r_f_joint5_4  角速度
        # 锤子 hammer_joint 的速度（世界系）
        qvel[26] : hammer 的线速度 vx
        qvel[27] : hammer 的线速度 vy
        qvel[28] : hammer 的线速度 vz
        qvel[29] : hammer 的角速度 wx
        qvel[30] : hammer 的角速度 wy
        qvel[31] : hammer 的角速度 wz


        tactile[0] : finger 1 的 pad 触摸力= 传感器 "touch_r_f_link1_pad" 的输出
        tactile[1] : finger 1 的触觉阵列平均绝对值= 传感器 "TS-F-A-1" 的 11 维数据的 mean(|·|)
        tactile[2] : finger 2 的 pad 触摸力 = "touch_r_f_link2_pad"
        tactile[3] : finger 2 的触觉阵列平均绝对值 = "TS-F-A-2" 的 mean(|·|)
        tactile[4] : finger 3 的 pad 触摸力= "touch_r_f_link3_pad"
        tactile[5] : finger 3 的触觉阵列平均绝对值= "TS-F-A-3" 的 mean(|·|)
        tactile[6] : finger 4 的 pad 触摸力= "touch_r_f_link4_pad"
        tactile[7] : finger 4 的触觉阵列平均绝对值= "TS-F-A-4" 的 mean(|·|)
        tactile[8] : finger 5 的 pad 触摸力= "touch_r_f_link5_pad"
        tactile[9] : finger 5 的触觉阵列平均绝对值= "TS-F-A-5" 的 mean(|·|)

        
        obs[  0: 33] -> 全部关节位置（6 臂 + 20 手 + 7 锤子位姿）
        obs[ 33: 65] -> 全部关节速度（6 臂 + 20 手 + 6 锤子速度）
        obs[ 65: 75] -> 5 根手指的触觉特征（每根 2 个值）

        print(self.data.qpos.shape, self.data.qvel.shape, self._get_tactile_vector().shape)
        """
        
        qpos = self.data.qpos.ravel()

        
        qvel = self.data.qvel.ravel()

        
        
        
        qvel = qvel[:26]

        
        tactile = self._get_tactile_vector()

        
        return np.concatenate([qpos, qvel, tactile]).astype(np.float32)


    def _compute_reward(self) -> Tuple[float, Dict[str, float]]:
        """
        奖励设计（解决“手没抓住但四元数一致奖励很高”的问题）：

        1. ori_reward_raw: 姿态相似度 = |dot(q_hammer, q_ee)| ∈ [0,1]
        2. tactile_mean_abs: 触觉强度平均值（基于 10 维触觉向量）
        3. contact_term: 基于 tactile_mean_abs 的 [0,1] 权重：
               tactile 很小 -> 没接触 -> contact_term ≈ 0
               tactile 适中 -> 正常抓住 -> contact_term ≈ 1
        4. 有效姿态奖励：
               ori_reward = ori_reward_raw * contact_term
           => 没接触时即使四元数完全一样，姿态奖励也 ~0
        5. 触觉惩罚：
               touch_penalty = tactile_penalty_scale * max(0, tactile_mean_abs - contact_safe)
        6. 总奖励：
               reward = ori_reward - touch_penalty
        """
        
        q_hammer = self.data.xquat[self.hammer_body_id]
        q_ee = self.data.xquat[self.ee_body_id]
        qh = q_hammer / np.linalg.norm(q_hammer)
        qe = q_ee / np.linalg.norm(q_ee)
        dot = float(np.clip(np.dot(qh, qe), -1.0, 1.0))
        ori_reward_raw = abs(dot)

        
        tactile_vec = self._get_tactile_vector()
        if tactile_vec.size == 0:
            tactile_mean_abs = 0.0
        else:
            tactile_mean_abs = float(np.mean(np.abs(tactile_vec)))

        
        contact_low = 0.01   
        contact_high = 0.10  
        contact_safe = 0.15  

        if contact_high > contact_low:
            contact_term = (tactile_mean_abs - contact_low) / (contact_high - contact_low)
        else:
            contact_term = 0.0
        contact_term = float(np.clip(contact_term, 0.0, 1.0))

        
        ori_reward = ori_reward_raw * contact_term

        
        over_touch = max(0.0, tactile_mean_abs - contact_safe)
        touch_penalty = self.tactile_penalty_scale * over_touch

        reward = ori_reward - touch_penalty

        angle = self._quat_diff_angle(q_hammer, q_ee)
        info = {
            "ori_reward_raw": float(ori_reward_raw),
            "contact_term": float(contact_term),
            "ori_reward": float(ori_reward),
            "tactile_mean_abs": tactile_mean_abs,
            "touch_penalty": float(touch_penalty),
            "angle_diff": float(angle),
            "is_success": float(angle < self.success_angle_threshold),
        }
        return float(reward), info

    
    
    

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        reset：
        - 用 XML 里的初始 qpos；
        - _step_count = 0；
        - 做 reset_warmup_steps 次预热（总仿真时间约 warmup_time 秒）：
            * 机械臂 ctrl 按 step=0（全部为 0）
            * 手指 ctrl=0
        - 预热不计入对外步数；
        - 预热后返回观测。
        """
        super().reset(seed=seed)

        self._step_count = 0

        mujoco.mj_resetData(self.model, self.data)
        
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        
        for _ in range(self.reset_warmup_steps):
            self._apply_arm_schedule_ctrl()
            mujoco.mj_step(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        info: Dict[str, Any] = {}
        self._last_reward = 0.0
        self._last_info = info
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        执行一步：
        - 先递增 _step_count（从 1 开始）；
        - 用当前 _step_count 决定机械臂第1/2关节的 ctrl；
        - 手指 ctrl 由 action 决定（只写入 ctrl_hand_actuator_ids）；
        - 仿真 frame_skip 步；
        - 计算奖励并打印。
        """
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.n_actions,):
            raise ValueError(
                f"动作维度应为 ({self.n_actions},)，实际为 {action.shape}"
            )

        
        self._step_count += 1

        
        self._apply_action(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        reward, info_reward = self._compute_reward()

        terminated = False
        truncated = self._step_count >= self.max_episode_steps

        info: Dict[str, Any] = dict(info_reward)
        info["step"] = self._step_count
        info["reward"] = float(reward)

        self._last_reward = float(reward)
        self._last_info = info

        
        
        
        
        
        
        
        
        
        
        

        
        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            with self.viewer.lock():
                self.viewer.sync()

        
        if self.render_mode == "rgb_array":
            info["rgb_array"] = self.render()

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode is None:
            return None

        if self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, width=1920, height=1080)
                

            
            if self.camera_id is not None:
                try:
                    self.renderer.update_scene(self.data, camera=self.camera_id)
                except TypeError:
                    
                    self.renderer.update_scene(self.data)
            else:
                self.renderer.update_scene(self.data)

            
            if self.camera_id is not None:
                try:
                    img = self.renderer.render(camera_id=self.camera_id)
                except TypeError:
                    img = self.renderer.render()
            else:
                img = self.renderer.render()

            return img

        if self.render_mode == "human":
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

            
            if self.camera_id is not None:
                try:
                    self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    self.viewer.cam.fixedcamid = self.camera_id
                except Exception:
                    pass

            with self.viewer.lock():
                self.viewer.sync()
            return None

        return None


    def close(self) -> None:
        self.renderer = None
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
        self.viewer = None

    
    
    
    def preproc(self, obs):
        """
        动态模型输入的预处理函数。

        当前 hammer 环境我们不做额外归一化或拆分，直接返回：
        - obs 可以是 np.ndarray 或 torch.Tensor
        - 形状保持不变
        """
        return obs

    def targ_proc(self, obs, next_obs):
        """
        动态模型的监督目标构造函数。

        让模型去拟合状态差分 Δs = s_{t+1} - s_t，所以这里返回 next_obs - obs。
        DPETS 在训练时会用:
            y = env.targ_proc(s_t, s_{t+1})
        然后模型输出的 pred ≈ Δs_hat，再通过 postproc 还原为 s_{t+1} 预测。

        支持 np.ndarray 和 torch.Tensor。
        """
        if isinstance(obs, np.ndarray):
            return next_obs - obs
        elif isinstance(obs, torch.Tensor):
            return next_obs - obs
        else:
            raise TypeError("Unsupported data type for observation in targ_proc")

    def postproc(self, obs, pred):
        """
        把模型预测的 Δs_hat 加回当前状态 obs，得到预测的下一状态：
            s_{t+1}^pred = s_t + Δs_hat

        DPETS 里面有地方会调用:
            predictions = self.env.postproc(states, mean)
        """
        if isinstance(obs, np.ndarray):
            return obs + pred
        elif isinstance(obs, torch.Tensor):
            return obs + pred
        else:
            raise TypeError("Unsupported data type for observation in postproc")


def load_npz_as_dict(npz_path='train_transitions.npz'):
    
    
    
    
    
    

    data = np.load(npz_path)
    data =  {k: data[k] for k in data.files}
    return data


def make_env_and_datasets(
        train_dataset_name = '/train_transitions.npz',
        xml_path  = "0_dexhand021_right_scene_handcol.xml",
        env_only=False,
        dataset_only=False,
    ):
    if not dataset_only:
        env = DexHandHammerEnv(
            xml_path=xml_path,
            render_mode="rgb_array",
            frame_skip=16,
        )
        eval_env = DexHandHammerEnv(
            xml_path=xml_path,
            render_mode="rgb_array",
            frame_skip=16,
        )
    train_dataset = load_npz_as_dict(train_dataset_name)
    
    if env_only:
        return env
    
    if dataset_only:
        return train_dataset
    else:
        return env, eval_env, train_dataset


