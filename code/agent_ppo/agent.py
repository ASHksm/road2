#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Agent class for Gorge Chase PPO.
峡谷追猎 PPO Agent 主类。
"""

import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import numpy as np
from kaiwudrl.interface.agent import BaseAgent

from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import ActData, ObsData
from agent_ppo.feature.preprocessor import Preprocessor
from agent_ppo.model.model import Model


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        torch.manual_seed(0)
        self.device = device
        self.model = Model(device).to(self.device)
        self.optimizer = torch.optim.Adam(
            params=self.model.parameters(),
            lr=Config.INIT_LEARNING_RATE_START,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        self.algorithm = Algorithm(self.model, self.optimizer, self.device, logger, monitor)
        self.preprocessor = Preprocessor()
        self.preprocessor.logger = logger
        self.last_action = -1
        self.logger = logger
        self.monitor = monitor
        self.flash_cooldown = 0
        self.flash_range_cardinal = 10.0
        self.flash_range_diagonal = 8.0
        self.flash_cooldown_duration = 100
        super().__init__(agent_type, device, logger, monitor)

    def reset(self, env_obs=None):
        """Reset per-episode state.

        每局开始时重置状态。
        """
        self.preprocessor.reset()
        self.last_action = -1
        self.flash_cooldown = 0

    def observation_process(self, env_obs):
        """Convert raw env_obs to ObsData and remain_info.

        将原始观测转换为 ObsData 和 remain_info。
        """
        feature, legal_action, reward = self.preprocessor.feature_process(env_obs, self.last_action)
        obs_data = ObsData(
            feature=list(feature),
            legal_action=legal_action,
        )
        remain_info = {"reward": reward}
        return obs_data, remain_info

    def predict(self, list_obs_data):
        """Stochastic inference for training (exploration).

        训练时随机采样动作（探索）。
        """
        feature = list_obs_data[0].feature
        legal_action = list_obs_data[0].legal_action

        # 递减闪现冷却
        if self.flash_cooldown > 0:
            self.flash_cooldown -= 1
        
        # Check for continuous same position (stuck agent)
        if hasattr(self.preprocessor, 'continuous_same_position_count') and \
           self.preprocessor.continuous_same_position_count >= 5:
            # Agent is stuck, force a random turn
            legal_actions = []
            for i in range(8):  # Only consider movement directions (0-7)
                if i < len(legal_action) and legal_action[i] == 1:
                    # Check if this direction is in collision directions
                    collision_dirs = getattr(self.preprocessor, 'collision_directions', set())
                    if i not in collision_dirs:
                        legal_actions.append(i)
            
            if legal_actions:
                # Randomly choose from legal actions that are not collision directions
                action = np.random.choice(legal_actions)
                # Return ActData object for consistency
                return [
                    ActData(
                        action=[action],
                        d_action=[action],
                        prob=[1.0 if i == action else 0.0 for i in range(len(legal_action))],
                        value=0.0,
                    )
                ]
            elif [i for i, val in enumerate(legal_action) if val == 1 and i < 8]:
                # Fallback: choose any legal movement action
                legal_movements = [i for i, val in enumerate(legal_action) if val == 1 and i < 8]
                action = np.random.choice(legal_movements)
                # Return ActData object for consistency
                return [
                    ActData(
                        action=[action],
                        d_action=[action],
                        prob=[1.0 if i == action else 0.0 for i in range(len(legal_action))],
                        value=0.0,
                    )
                ]
        
        # Check for dead end with blocked exit by monster
        # If in dead end, exit blocked, has flash, and monster distance < 5, use flash
        if hasattr(self.preprocessor, 'is_exit_blocked') and \
           self.preprocessor.is_exit_blocked and \
           self.flash_cooldown == 0 and \
           hasattr(self.preprocessor, 'monster_distance') and \
           self.preprocessor.monster_distance < 5.0:
            # Force flash action in the escape direction
            # Convert escape direction to flash action
            if hasattr(self.preprocessor, 'escape_direction') and self.preprocessor.escape_direction:
                dx, dz = self.preprocessor.escape_direction
                # Map direction to action (8-15 are flash actions)
                if dx == 1 and dz == 0:
                    flash_action = 8  # Right
                elif dx == -1 and dz == 0:
                    flash_action = 12  # Left
                elif dx == 0 and dz == 1:
                    flash_action = 10  # Up
                elif dx == 0 and dz == -1:
                    flash_action = 14  # Down
                elif dx == 1 and dz == 1:
                    flash_action = 9  # Up-right
                elif dx == -1 and dz == 1:
                    flash_action = 11  # Up-left
                elif dx == 1 and dz == -1:
                    flash_action = 15  # Down-right
                elif dx == -1 and dz == -1:
                    flash_action = 13  # Down-left
                else:
                    # Fallback: choose any available flash action
                    flash_actions = [i for i in range(8, min(16, len(legal_action))) if legal_action[i] == 1]
                    if flash_actions:
                        flash_action = np.random.choice(flash_actions)
                    else:
                        # No flash actions available, continue with normal prediction
                        pass
                
                # Check if flash action is legal
                if 'flash_action' in locals() and flash_action < len(legal_action) and legal_action[flash_action] == 1:
                    # Return ActData object for consistency
                    return [
                        ActData(
                            action=[flash_action],
                            d_action=[flash_action],
                            prob=[1.0 if i == flash_action else 0.0 for i in range(len(legal_action))],
                            value=0.0,
                        )
                    ]
        
        # Check for dead end with blocked exit by monster - no flash available
        # If in dead end, exit blocked, no flash, move opposite to monster direction
        if hasattr(self.preprocessor, 'is_exit_blocked') and \
           self.preprocessor.is_exit_blocked and \
           self.flash_cooldown > 0:
            # Calculate opposite direction of monster
            if hasattr(self.preprocessor, 'monsters') and self.preprocessor.monsters:
                # Find closest monster
                closest_monster = None
                min_distance = float('inf')
                for monster in self.preprocessor.monsters:
                    if monster.get("is_in_view", 0):
                        m_pos = monster["pos"]
                        if hasattr(self.preprocessor, 'hero_pos'):
                            hero_pos = self.preprocessor.hero_pos
                            distance = np.sqrt(
                                (hero_pos["x"] - m_pos["x"]) ** 2 + 
                                (hero_pos["z"] - m_pos["z"]) ** 2
                            )
                            if distance < min_distance:
                                min_distance = distance
                                closest_monster = monster
                
                if closest_monster and hasattr(self.preprocessor, 'hero_pos'):
                    hero_pos = self.preprocessor.hero_pos
                    m_pos = closest_monster["pos"]
                    # Calculate direction from hero to monster
                    dx = m_pos["x"] - hero_pos["x"]
                    dz = m_pos["z"] - hero_pos["z"]
                    
                    # Calculate opposite direction
                    if abs(dx) > abs(dz):
                        # Move horizontally opposite
                        if dx > 0:
                            opposite_dir = 4  # Left
                        else:
                            opposite_dir = 0  # Right
                    else:
                        # Move vertically opposite
                        if dz > 0:
                            opposite_dir = 6  # Down
                        else:
                            opposite_dir = 2  # Up
                    
                    # Check if opposite direction is legal
                    if opposite_dir < len(legal_action) and legal_action[opposite_dir] == 1:
                        # Return ActData object for consistency
                        return [
                            ActData(
                                action=[opposite_dir],
                                d_action=[opposite_dir],
                                prob=[1.0 if i == opposite_dir else 0.0 for i in range(len(legal_action))],
                                value=0.0,
                            )
                        ]
                    else:
                        # Fallback: choose any legal movement action
                        legal_movements = [i for i, val in enumerate(legal_action) if val == 1 and i < 8]
                        if legal_movements:
                            action = np.random.choice(legal_movements)
                            # Return ActData object for consistency
                            return [
                                ActData(
                                    action=[action],
                                    d_action=[action],
                                    prob=[1.0 if i == action else 0.0 for i in range(len(legal_action))],
                                    value=0.0,
                                )
                            ]

        logits, value, prob = self._run_model(feature, legal_action)

        # 确保概率数组长度与动作空间一致
        action_num = len(prob)
        
        # 对于闪现动作（8-15），如果冷却未结束，将概率设为0
        # 同时，只有当怪物距离小于7格时才允许使用闪现
        monster_distance = float('inf')
        # 尝试获取怪物距离信息（这里需要根据实际特征结构调整）
        # 假设特征中包含怪物距离信息
        if hasattr(self.preprocessor, 'min_monster_distance'):
            monster_distance = self.preprocessor.min_monster_distance
        
        for i in range(8, min(16, action_num)):
            if self.flash_cooldown > 0 or monster_distance >= 7.0:
                prob[i] = 0.0

        # 重新归一化概率
        prob_sum = np.sum(prob)
        if prob_sum > 0:
            prob = prob / prob_sum

        action = self._legal_sample(prob, use_max=False)
        d_action = self._legal_sample(prob, use_max=True)

        return [
            ActData(
                action=[action],
                d_action=[d_action],
                prob=list(prob),
                value=value,
            )
        ]

    def exploit(self, env_obs):
        """Greedy inference for evaluation.

        评估时贪心选择动作（利用）。
        """
        feature, legal_action, reward = self.preprocessor.feature_process(env_obs, self.last_action)

        # 处理16个动作空间：0-7为移动，8-15为闪现
        if self.flash_cooldown > 0:
            self.flash_cooldown -= 1

        # 检查是否为闪现动作（8-15）
        flash_utility_idx = 472
        flash_utility = feature[flash_utility_idx] if flash_utility_idx < len(feature) else 0.0

        obs_data = ObsData(
            feature=list(feature),
            legal_action=legal_action,
        )
        act_data = self.predict([obs_data])
        action = self.action_process(act_data[0], is_stochastic=False)

        # 处理闪现动作，确保动作索引在有效范围内
        action_num = len(act_data[0].prob)
        if action >= 8 and action < min(16, action_num) and self.flash_cooldown == 0:
            flash_direction = action - 8  # 转换为0-7的方向
            best_action = flash_direction
            if best_action is not None:
                observation = env_obs["observation"]
                frame_state = observation["frame_state"]
                map_info = observation["map_info"]
                hero = frame_state["heroes"]
                hero_pos = hero["pos"]
                target_pos = self._calculate_flash_target(hero_pos, best_action, map_info)

                if target_pos:
                    self.logger.info(f"Using flash! Utility: {flash_utility:.2f}, Target: {target_pos}")
                    self.flash_cooldown = self.flash_cooldown_duration
                    self.last_action = action  # 保存完整动作
                    env_obs['used_flash'] = True
                    return action

        # 处理移动动作
        self.last_action = action
        return action

    def _calculate_flash_distance(self, action):
        """Calculate flash distance based on action direction.

        上下左右闪现10格，斜向闪现8格。
        """
        if action in [0, 1, 2, 3]:
            return self.flash_range_cardinal
        else:
            return self.flash_range_diagonal

    def _calculate_flash_target(self, hero_pos, action, map_info):
        """Calculate flash target position with obstacle detection and fallback.

        计算闪现目标位置，包含障碍物检测和回退逻辑。
        """
        direction_vectors = {
            0: (-1, 0),
            1: (0, 1),
            2: (1, 0),
            3: (0, -1),
            4: (-1, 1),
            5: (1, 1),
            6: (-1, -1),
            7: (1, -1),
        }

        dx, dy = direction_vectors[action]
        distance = self._calculate_flash_distance(action)

        steps = int(distance)
        step_size = distance / steps if steps > 0 else distance

        for i in range(1, steps + 1):
            current_distance = step_size * i
            target_x = hero_pos["x"] + dx * current_distance
            target_z = hero_pos["z"] + dy * current_distance

            if target_x < 0 or target_x >= 128 or target_z < 0 or target_z >= 128:
                continue

            if self._is_position_valid(target_x, target_z, map_info):
                if i == steps:
                    return (target_x, target_z)
                else:
                    next_distance = step_size * (i + 1)
                    next_x = hero_pos["x"] + dx * next_distance
                    next_z = hero_pos["z"] + dy * next_distance

                    if next_x < 0 or next_x >= 128 or next_z < 0 or next_z >= 128:
                        return (target_x, target_z)

                    if not self._is_position_valid(next_x, next_z, map_info):
                        return (target_x, target_z)

        return None

    def _select_flash_target(self, env_obs):
        """Select the best target position for flash.

        选择闪现的最佳目标位置。
        """
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        map_info = observation["map_info"]

        hero = frame_state["heroes"]
        hero_pos = hero["pos"]
        monsters = frame_state.get("monsters", [])
        buffs = frame_state.get("buffs", [])
        treasures = frame_state.get("treasures", [])

        best_action = None
        best_score = -float('inf')

        for action in range(8):
            target_pos = self._calculate_flash_target(hero_pos, action, map_info)
            if not target_pos:
                continue

            target_x, target_z = target_pos

            score = 0.0

            for monster in monsters:
                if monster.get("is_in_view", 0):
                    m_pos = monster["pos"]
                    dist = np.sqrt((target_x - m_pos["x"]) ** 2 + (target_z - m_pos["z"]) ** 2)
                    score += dist * 0.1

            for buff in buffs:
                buff_pos = buff["pos"]
                dist = np.sqrt((target_x - buff_pos["x"]) ** 2 + (target_z - buff_pos["z"]) ** 2)
                if dist < 15.0:
                    score += (15.0 - dist) * 0.1

            for treasure in treasures:
                treasure_pos = treasure["pos"]
                dist = np.sqrt((target_x - treasure_pos["x"]) ** 2 + (target_z - treasure_pos["z"]) ** 2)
                if dist < 20.0:
                    score += (20.0 - dist) * 0.15

            center_x, center_y = 64.0, 64.0
            dist_to_center = np.sqrt((target_x - center_x) ** 2 + (target_z - center_y) ** 2)
            score += dist_to_center * 0.01

            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def _select_flash_direction_from_obs(self, obs_data):
        """Select best flash direction from ObsData (for training).

        从ObsData中选择最佳闪现方向（用于训练时）。
        """
        feature = obs_data.feature

        monster1_dir_x = feature[9] if feature[4] > 0 else 0.0
        monster1_dir_y = feature[10] if feature[4] > 0 else 0.0

        monster2_dir_x = feature[16] if feature[11] > 0 else 0.0
        monster2_dir_y = feature[17] if feature[11] > 0 else 0.0

        direction_vectors = {
            0: (-1, 0),
            1: (0, 1),
            2: (1, 0),
            3: (0, -1),
            4: (-1, 1),
            5: (1, 1),
            6: (-1, -1),
            7: (1, -1),
        }

        avg_danger_x = 0.0
        avg_danger_y = 0.0
        monster_count = 0

        if feature[4] > 0:
            avg_danger_x += monster1_dir_x
            avg_danger_y += monster1_dir_y
            monster_count += 1
        if feature[11] > 0:
            avg_danger_x += monster2_dir_x
            avg_danger_y += monster2_dir_y
            monster_count += 1

        if monster_count == 0:
            return None

        danger_mag = np.sqrt(avg_danger_x**2 + avg_danger_y**2)
        if danger_mag > 0:
            avg_danger_x /= danger_mag
            avg_danger_y /= danger_mag

        best_action = None
        best_score = -float('inf')

        for action in range(8):
            dx, dy = direction_vectors[action]
            escape_score = -(dx * avg_danger_x + dy * avg_danger_y)

            if escape_score > best_score:
                best_score = escape_score
                best_action = action

        return best_action

    def _is_position_valid(self, x, z, map_info):
        """Check if a position is valid (not in a wall).

        检查位置是否有效（不在墙内）。
        """
        if map_info is None or len(map_info) < 13:
            return True

        center = len(map_info) // 2
        map_x = int(center + (x - 64) / 4)
        map_z = int(center + (z - 64) / 4)

        if 0 <= map_x < len(map_info) and 0 <= map_z < len(map_info[0]):
            return map_info[map_x][map_z] == 0

        return False

    def learn(self, list_sample_data):
        """Train the model.

        训练模型。
        """
        return self.algorithm.learn(list_sample_data)

    def save_model(self, path=None, id="1"):
        """Save model checkpoint.

        保存模型检查点。
        """
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        state_dict_cpu = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        torch.save(state_dict_cpu, model_file_path)
        self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        """Load model checkpoint.

        加载模型检查点。
        """
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        self.model.load_state_dict(torch.load(model_file_path, map_location=self.device))
        self.logger.info(f"load model {model_file_path} successfully")

    def action_process(self, act_data, is_stochastic=True):
        """Unpack ActData to int action and update last_action.

        解包 ActData 为 int 动作并记录 last_action。
        """
        if isinstance(act_data, int):
            # Direct integer action
            action = act_data
        else:
            # ActData object
            action = act_data.action if is_stochastic else act_data.d_action
            if isinstance(action, (list, np.ndarray)) and len(action) > 0:
                action = action[0]
        self.last_action = int(action)
        return int(action)

    def _run_model(self, feature, legal_action):
        """Run model inference, return logits, value, prob.

        执行模型推理，返回 logits、value 和动作概率。
        """
        self.model.set_eval_mode()
        obs_tensor = torch.tensor(np.array([feature]), dtype=torch.float32).to(self.device)

        with torch.no_grad():
            logits, value = self.model(obs_tensor, inference=True)

        logits_np = logits.cpu().numpy()[0]
        value_np = value.cpu().numpy()[0]

        # 确保legal_action与logits长度一致
        if len(legal_action) != len(logits_np):
            self.logger.warning(f"Legal action length ({len(legal_action)}) doesn't match logits length ({len(logits_np)}). Adjusting...")
            # 调整legal_action长度
            if len(legal_action) > len(logits_np):
                legal_action = legal_action[:len(logits_np)]
            else:
                legal_action = legal_action + [0] * (len(logits_np) - len(legal_action))

        legal_action_np = np.array(legal_action, dtype=np.float32)
        prob = self._legal_soft_max(logits_np, legal_action_np)

        return logits_np, value_np, prob

    def _legal_soft_max(self, input_hidden, legal_action):
        """Softmax with legal action masking (numpy).

        合法动作掩码下的 softmax（numpy 版）。
        """
        _w, _e = 1e20, 1e-5
        tmp = input_hidden - _w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_w, 1)
        tmp = (np.exp(tmp) + _e) * legal_action
        return tmp / (np.sum(tmp, keepdims=True) * 1.00001)

    def _legal_sample(self, probs, use_max=False):
        """Sample action from probability distribution.

        按概率分布采样动作。
        """
        if use_max:
            return int(np.argmax(probs))
        
        # 确保概率数组有效
        probs = np.array(probs, dtype=np.float64)
        
        # 处理NaN值
        if np.isnan(probs).any():
            self.logger.warning("Probabilities contain NaN values. Using uniform distribution.")
            probs = np.ones_like(probs) / len(probs)
        
        # 处理负值
        probs = np.maximum(probs, 0.0)
        
        # 确保概率总和为1，防止multinomial采样失败
        prob_sum = np.sum(probs)
        if prob_sum > 0:
            probs = probs / prob_sum
            # 确保总和严格等于1.0，避免浮点数精度问题
            probs[-1] = 1.0 - np.sum(probs[:-1])
            # 再次确保所有值在[0, 1]范围内
            probs = np.clip(probs, 0.0, 1.0)
            # 最后再次归一化
            prob_sum = np.sum(probs)
            if prob_sum > 0:
                probs = probs / prob_sum
        else:
            # 如果所有概率都为0，随机选择一个动作
            probs = np.ones_like(probs) / len(probs)
        
        return int(np.argmax(np.random.multinomial(1, probs, size=1)))