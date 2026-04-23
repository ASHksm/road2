#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Feature preprocessor and reward design for Gorge Chase PPO.
峡谷追猎 PPO 特征预处理与奖励设计。
"""

import numpy as np

# Map size / 地图尺寸（128×128）
MAP_SIZE = 128.0
# Max monster speed / 最大怪物速度
MAX_MONSTER_SPEED = 5.0
# Max distance bucket / 距离桶最大值
MAX_DIST_BUCKET = 5.0
# Max flash cooldown / 最大闪现冷却步数
MAX_FLASH_CD = 2000.0
# Max buff duration / buff最大持续时间
MAX_BUFF_DURATION = 50.0
# Max item distance / 物品最大距离
MAX_ITEM_DIST = 50.0
# Max wall distance / 墙体最大距离
MAX_WALL_DIST = 20.0
# Max collision penalty / 最大撞墙惩罚
MAX_COLLISION_PENALTY = -1.0
# Safety threshold for flash / 闪现安全阈值
FLASH_SAFETY_THRESHOLD = 10.0


def _norm(v, v_max, v_min=0.0):
    """Normalize value to [0, 1].

    将值归一化到 [0, 1]。
    """
    v = float(np.clip(v, v_min, v_max))
    return (v - v_min) / (v_max - v_min) if (v_max - v_min) > 1e-6 else 0.0


def _calculate_direction(hero_pos, target_pos):
    """Calculate direction from hero to target.

    计算从英雄到目标的方向。
    """
    dx = target_pos["x"] - hero_pos["x"]
    dy = target_pos["z"] - hero_pos["z"]
    dist = np.sqrt(dx**2 + dy**2)
    if dist < 0.1:
        return 0.0, 0.0
    return dx / dist, dy / dist


class Preprocessor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.step_no = 0
        self.max_step = 200
        self.last_min_monster_dist_norm = 0.5
        self.last_position = None
        self.collision_count = 0
        self.last_action = -1
        self.visited_positions = set()
        # Monster tracking for behavior prediction
        self.monster_positions = {}  # Track previous monster positions
        self.monster_speeds = {}      # Track previous monster speeds
        # Treasure and buff tracking for blocked items
        self.unreachable_treasures = []  # List of (x, z) positions of blocked treasures
        self.unreachable_buffs = []      # List of (x, z) positions of blocked buffs
        self.last_safe_position = None   # Last known safe position for backtracking
        self.stuck_count = 0             # Counter for detecting stuck state
        # Flash tracking for RL reward
        self.flash_used_this_episode = False
        self.flash_position_before = None
        self.min_monster_dist_before_flash = float('inf')
        self.min_monster_dist_after_flash = float('inf')
        self.flash_steps_count = 0  # Track steps since last flash
        # Position history for anti-grinding reward
        self.position_history = []  # Track last 10 positions
        # Seen treasures for first-seen reward
        self.seen_treasures = set()  # Track treasure positions that have been seen
        # Cached item positions for features
        self.cached_treasures = set()  # Cached treasure positions (cleared when picked)
        self.cached_buffs = set()  # Cached buff positions (never cleared)
        # Continuous position tracking
        self.continuous_same_position_count = 0  # Track consecutive same positions
        self.last_position = None  # Last position
        # Collision direction tracking
        self.collision_directions = set()  # Track directions that caused collisions
        # Monster distance tracking
        self.min_monster_distance = float('inf')  # Minimum distance to any monster
        # Dead end exit blocked tracking
        self.is_exit_blocked = False  # Whether dead end exit is blocked by monsters
        self.monster_distance = float('inf')  # Distance to monster blocking exit
        self.escape_direction = None  # Current escape direction
        # Current state for agent access
        self.monsters = []  # Current monsters in view
        self.hero_pos = None  # Current hero position

    def _extract_item_features(self, items, hero_pos):
        """Extract features for items (buffs and treasures).

        提取物品（buff和宝箱）的特征。
        """
        if not items:
            return np.zeros(7, dtype=np.float32)
        
        # Find nearest item
        nearest_item = None
        min_dist = float('inf')
        
        for item in items:
            item_pos = item.get("pos", {"x": 0, "z": 0})
            dist = np.sqrt((hero_pos["x"] - item_pos["x"]) ** 2 + (hero_pos["z"] - item_pos["z"]) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest_item = item
        
        if nearest_item:
            item_pos = nearest_item.get("pos", {"x": 0, "z": 0})
            item_x_norm = _norm(item_pos["x"], MAP_SIZE)
            item_z_norm = _norm(item_pos["z"], MAP_SIZE)
            dist_norm = _norm(min_dist, MAX_ITEM_DIST)
            is_in_view = float(nearest_item.get("is_in_view", 1))
            item_type = float(nearest_item.get("type", 0))  # 0 for buff, 1 for treasure
            # Calculate direction to item
            dir_x, dir_y = _calculate_direction(hero_pos, item_pos)
            return np.array([is_in_view, item_x_norm, item_z_norm, dist_norm, item_type, dir_x, dir_y], dtype=np.float32)
        else:
            return np.zeros(7, dtype=np.float32)

    def _calculate_wall_distance(self, map_info, hero_pos):
        """Calculate distance to nearest wall.

        计算到最近墙体的距离。
        """
        if map_info is None or len(map_info) < 13:
            return MAX_WALL_DIST
        
        center = len(map_info) // 2
        min_dist = MAX_WALL_DIST
        
        # Check 5x5 area around hero
        for row in range(center - 2, center + 3):
            for col in range(center - 2, center + 3):
                if 0 <= row < len(map_info) and 0 <= col < len(map_info[0]):
                    if map_info[row][col] != 0:
                        # Calculate distance from center to wall
                        dist = np.sqrt((row - center) ** 2 + (col - center) ** 2)
                        if dist < min_dist:
                            min_dist = dist
        
        return min_dist

    def _detect_collision(self, hero_pos):
        """Detect if hero has collided with wall.

        检测英雄是否与墙体碰撞。
        """
        # Simplified collision detection based on wall distance
        # In a real implementation, this would use the actual collision data from env_obs
        if self.last_position is not None:
            # If position hasn't changed and we're near a wall, likely collided
            dist_moved = np.sqrt(
                (hero_pos["x"] - self.last_position["x"]) ** 2 + 
                (hero_pos["z"] - self.last_position["z"]) ** 2
            )
            if dist_moved < 0.1:
                return True
        return False

    def _calculate_flash_utility(self, hero_pos, monsters, map_info):
        """Calculate utility of using flash.

        计算使用闪现的效用。
        """
        if not monsters:
            return 0.0
        
        # Calculate distance to nearest monster
        min_monster_dist = float('inf')
        for monster in monsters:
            if monster.get("is_in_view", 0):
                m_pos = monster["pos"]
                dist = np.sqrt((hero_pos["x"] - m_pos["x"]) ** 2 + (hero_pos["z"] - m_pos["z"]) ** 2)
                if dist < min_monster_dist:
                    min_monster_dist = dist
        
        # Flash is more useful when monster is close
        if min_monster_dist < FLASH_SAFETY_THRESHOLD:
            return 1.0 - _norm(min_monster_dist, FLASH_SAFETY_THRESHOLD)
        return 0.0
    
    def _predict_monster_behavior(self, monsters, hero_pos):
        """Predict monster behavior based on previous positions.

        根据之前的位置预测怪物行为。
        """
        monster_behavior_features = []
        
        for i, monster in enumerate(monsters):
            if not monster.get("is_in_view", 0):
                # Monster not in view, add zeros
                monster_behavior_features.extend([0.0, 0.0, 0.0])
                continue
            
            m_pos = monster["pos"]
            monster_id = f"monster_{i}"
            
            # Calculate movement direction and speed
            move_dir_x, move_dir_y, speed = 0.0, 0.0, 0.0
            
            if monster_id in self.monster_positions:
                prev_pos = self.monster_positions[monster_id]
                dx = m_pos["x"] - prev_pos["x"]
                dy = m_pos["z"] - prev_pos["z"]
                dist = np.sqrt(dx**2 + dy**2)
                if dist > 0.1:
                    move_dir_x = dx / dist
                    move_dir_y = dy / dist
                    speed = dist
            
            # Update monster position tracking
            self.monster_positions[monster_id] = m_pos.copy()
            self.monster_speeds[monster_id] = speed
            
            # Calculate direction towards hero
            hero_dir_x, hero_dir_y = _calculate_direction(m_pos, hero_pos)
            
            # Add behavior features
            monster_behavior_features.extend([move_dir_x, move_dir_y, speed])
        
        # Pad with zeros for missing monsters (up to 2 monsters)
        while len(monster_behavior_features) < 6:  # 3 features per monster * 2 monsters
            monster_behavior_features.append(0.0)
        
        return monster_behavior_features
    
    def _calculate_path_utility(self, hero_pos, monsters, map_info):
        """Calculate utility of different paths.

        计算不同路径的效用。
        """
        # Simple path utility calculation based on distance to monsters and walls
        path_utility = []
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]  # Right, Left, Up, Down
        
        for dx, dy in directions:
            # Calculate potential position
            potential_x = hero_pos["x"] + dx * 2  # Move 2 units in direction
            potential_y = hero_pos["z"] + dy * 2
            
            # Check if position is within bounds
            if potential_x < 0 or potential_x >= MAP_SIZE or potential_y < 0 or potential_y >= MAP_SIZE:
                path_utility.append(0.0)
                continue
            
            # Check if position is valid (not in wall)
            if map_info is not None and len(map_info) >= 13:
                center = len(map_info) // 2
                map_x = int(center + (potential_x - 64) / 4)
                map_y = int(center + (potential_y - 64) / 4)
                if 0 <= map_x < len(map_info) and 0 <= map_y < len(map_info[0]):
                    if map_info[map_x][map_y] != 0:
                        path_utility.append(0.0)
                        continue
            
            # Calculate distance to nearest monster from potential position
            min_monster_dist = float('inf')
            for monster in monsters:
                if monster.get("is_in_view", 0):
                    m_pos = monster["pos"]
                    dist = np.sqrt((potential_x - m_pos["x"]) ** 2 + (potential_y - m_pos["z"]) ** 2)
                    if dist < min_monster_dist:
                        min_monster_dist = dist
            
            # Calculate utility based on monster distance
            utility = _norm(min_monster_dist, MAP_SIZE * 1.41)
            path_utility.append(utility)
        
        return path_utility
    
    def _can_reach_position(self, hero_pos, target_pos, map_info):
        """Check if target position can be reached from hero position.

        检查目标位置是否可从英雄位置到达。
        Uses BFS to find a path avoiding walls.
        """
        if map_info is None or len(map_info) < 21:
            return True  # Assume reachable if no map info
        
        # Simple check: direct line of sight without walls
        # For more accurate pathfinding, would need BFS/A*
        center = len(map_info) // 2
        hero_map_x = int(center + (hero_pos["x"] - 64) / 4)
        hero_map_z = int(center + (hero_pos["z"] - 64) / 4)
        target_map_x = int(center + (target_pos["x"] - 64) / 4)
        target_map_z = int(center + (target_pos["z"] - 64) / 4)
        
        # Check if target is in bounds
        if not (0 <= target_map_x < len(map_info) and 0 <= target_map_z < len(map_info[0])):
            return False
        
        # Check if target is a wall
        if map_info[target_map_x][target_map_z] != 0:
            return False
        
        # Simple BFS to check reachability
        visited = set()
        queue = [(hero_map_x, hero_map_z)]
        visited.add((hero_map_x, hero_map_z))
        
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        max_iterations = 500  # Limit search to prevent infinite loop
        
        while queue and max_iterations > 0:
            max_iterations -= 1
            x, z = queue.pop(0)
            
            if x == target_map_x and z == target_map_z:
                return True
            
            for dx, dz in directions:
                nx, nz = x + dx, z + dz
                if (0 <= nx < len(map_info) and 0 <= nz < len(map_info[0]) and 
                    (nx, nz) not in visited and map_info[nx][nz] == 0):
                    visited.add((nx, nz))
                    queue.append((nx, nz))
        
        return False
    
    def _calculate_bfs_features(self, hero_pos, map_info):
        """Calculate BFS distance features for the 21x21 map.

        计算 21x21 地图的 BFS 距离特征。
        """
        if map_info is None or len(map_info) < 21:
            return np.zeros(441, dtype=np.float32)

        # Convert world coordinates to map coordinates (21x21 grid)
        center = len(map_info) // 2
        start_x = int(center + (hero_pos["x"] - 64) / 4)
        start_z = int(center + (hero_pos["z"] - 64) / 4)

        # Check if hero position is within bounds
        if not (0 <= start_x < len(map_info) and 0 <= start_z < len(map_info[0])):
            return np.zeros(441, dtype=np.float32)

        # BFS to calculate distances
        distances = np.full((21, 21), -1, dtype=np.float32)
        queue = [(start_x, start_z)]
        distances[start_x, start_z] = 0

        directions = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        max_steps = 500  # Limit to prevent infinite loops

        while queue and max_steps > 0:
            max_steps -= 1
            x, z = queue.pop(0)

            for dx, dz in directions:
                nx, nz = x + dx, z + dz
                if (0 <= nx < 21 and 0 <= nz < 21 and 
                    distances[nx, nz] == -1 and map_info[nx][nz] == 0):  # 0=可通行
                    distances[nx, nz] = distances[x, z] + 1
                    queue.append((nx, nz))

        # Normalize distances
        max_dist = np.max(distances[distances != -1]) if np.any(distances != -1) else 1.0
        distances[distances == -1] = max_dist  # Set unreachable cells to max distance
        distances = distances / (max_dist + 1e-6)  # Normalize to [0, 1]

        return distances.flatten().astype(np.float32)
    
    def _detect_dead_end(self, hero_pos, map_info):
        """Detect if current position is a dead end.

        检测当前位置是否是死胡同。
        Returns True if stuck, also returns suggested escape direction.
        """
        if map_info is None or len(map_info) < 21:
            return False, None
        
        center = len(map_info) // 2
        hero_map_x = int(center + (hero_pos["x"] - 64) / 4)
        hero_map_z = int(center + (hero_pos["z"] - 64) / 4)
        
        # Count available exits (not walls and within bounds)
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        available_exits = []
        
        for dx, dz in directions:
            nx, nz = hero_map_x + dx, hero_map_z + dz
            if (0 <= nx < len(map_info) and 0 <= nz < len(map_info[0]) and 
                map_info[nx][nz] == 0):
                available_exits.append((dx, dz))
        
        # If only one exit, might be a corridor
        # If zero exits, definitely stuck
        if len(available_exits) == 0:
            return True, None
        
        # Check if we're stuck in a corner (only one exit and it's the way we came)
        if len(available_exits) == 1:
            return True, available_exits[0]
        
        # Dead end if fewer than 2 exits
        if len(available_exits) < 2:
            return True, available_exits[0] if available_exits else None
        
        return False, None
    
    def _is_exit_blocked_by_monster(self, hero_pos, escape_dir, monsters):
        """Check if the exit of a dead end is blocked by monsters.

        检查死胡同的出口是否被怪物堵住。
        Returns True if exit is blocked, and the distance to the closest monster.
        """
        if not escape_dir or not monsters:
            return False, float('inf')
        
        # Calculate exit position
        exit_pos = {
            "x": hero_pos["x"] + escape_dir[0] * 2,  # Look 2 steps ahead
            "z": hero_pos["z"] + escape_dir[1] * 2
        }
        
        min_distance = float('inf')
        for monster in monsters:
            if monster.get("is_in_view", 0):
                m_pos = monster["pos"]
                distance = np.sqrt(
                    (exit_pos["x"] - m_pos["x"]) ** 2 + 
                    (exit_pos["z"] - m_pos["z"]) ** 2
                )
                if distance < min_distance:
                    min_distance = distance
        
        # Consider exit blocked if monster is within 5 grid units
        return min_distance < 5.0, min_distance
    
    def _find_escape_direction(self, hero_pos, map_info, preferred_direction=None):
        """Find escape direction when stuck.

        当被困时找到逃脱方向。
        """
        if map_info is None or len(map_info) < 21:
            return None
        
        center = len(map_info) // 2
        hero_map_x = int(center + (hero_pos["x"] - 64) / 4)
        hero_map_z = int(center + (hero_pos["z"] - 64) / 4)
        
        # BFS to find nearest open area
        visited = set()
        queue = [(hero_map_x, hero_map_z, [])]
        visited.add((hero_map_x, hero_map_z))
        
        directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        max_iterations = 200
        
        while queue and max_iterations > 0:
            max_iterations -= 1
            x, z, path = queue.pop(0)
            
            # Found a position with more than one exit
            exit_count = 0
            for dx, dz in directions:
                nx, nz = x + dx, z + dz
                if (0 <= nx < len(map_info) and 0 <= nz < len(map_info[0]) and 
                    map_info[nx][nz] == 0):
                    exit_count += 1
            
            if exit_count > 1 and len(path) > 0:
                # Return first direction in path
                if len(path) > 0:
                    return path[0]
            
            for dx, dz in directions:
                nx, nz = x + dx, z + dz
                if (0 <= nx < len(map_info) and 0 <= nz < len(map_info[0]) and 
                    (nx, nz) not in visited and map_info[nx][nz] == 0):
                    visited.add((nx, nz))
                    new_path = path + [(dx, dz)]
                    queue.append((nx, nz, new_path))
        
        return None

    def feature_process(self, env_obs, last_action):
        """Process env_obs into feature vector, legal_action mask, and reward.

        将 env_obs 转换为特征向量、合法动作掩码和即时奖励。
        """
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        env_info = observation["env_info"]
        map_info = observation["map_info"]
        legal_act_raw = observation["legal_action"]

        # 打印环境返回的合法动作，了解实际动作空间大小
        if hasattr(self, 'logger') and self.logger:
            self.logger.info(f"Legal action raw: {legal_act_raw}, type: {type(legal_act_raw)}")

        self.step_no = observation["step_no"]
        self.max_step = env_info.get("max_step", 200)

        # Hero features (4D) / 英雄特征
        hero = frame_state["heroes"]
        hero_pos = hero["pos"]
        
        # Update current state for agent access
        self.hero_pos = hero_pos
        # Use relative coordinates centered at 64,64
        hero_x_rel = (hero_pos["x"] - 64) / 64  # Range: [-1, 1]
        hero_z_rel = (hero_pos["z"] - 64) / 64  # Range: [-1, 1]
        flash_cd_norm = _norm(hero["flash_cooldown"], MAX_FLASH_CD)
        buff_remain_norm = _norm(hero["buff_remaining_time"], MAX_BUFF_DURATION)

        hero_feat = np.array([hero_x_rel, hero_z_rel, flash_cd_norm, buff_remain_norm], dtype=np.float32)

        # Monster features (5D x 2) / 怪物特征
        monsters = frame_state.get("monsters", [])
        # Update current state for agent access
        self.monsters = monsters
        monster_feats = []
        # Calculate minimum monster distance
        self.min_monster_distance = float('inf')
        for i in range(2):
            if i < len(monsters):
                m = monsters[i]
                is_in_view = float(m.get("is_in_view", 0))
                m_pos = m["pos"]
                if is_in_view:
                    m_x_norm = _norm(m_pos["x"], MAP_SIZE)
                    m_z_norm = _norm(m_pos["z"], MAP_SIZE)
                    m_speed_norm = _norm(m.get("speed", 1), MAX_MONSTER_SPEED)

                    # Euclidean distance / 欧式距离
                    raw_dist = np.sqrt((hero_pos["x"] - m_pos["x"]) ** 2 + (hero_pos["z"] - m_pos["z"]) ** 2)
                    dist_norm = _norm(raw_dist, MAP_SIZE * 1.41)
                    
                    # Update minimum monster distance
                    if raw_dist < self.min_monster_distance:
                        self.min_monster_distance = raw_dist
                    
                    # Direction to monster
                    dir_x, dir_y = _calculate_direction(hero_pos, m_pos)
                else:
                    m_x_norm = 0.0
                    m_z_norm = 0.0
                    m_speed_norm = 0.0
                    dist_norm = 1.0
                    dir_x, dir_y = 0.0, 0.0
                monster_feats.append(
                    np.array([is_in_view, m_x_norm, m_z_norm, m_speed_norm, dist_norm, dir_x, dir_y], dtype=np.float32)
                    )
            else:
                monster_feats.append(np.zeros(7, dtype=np.float32))
        
        # If no monsters in view, set to a large value
        if self.min_monster_distance == float('inf'):
            self.min_monster_distance = 999.0

        # Item features (7D x 2) / 物品特征
        organs = frame_state.get("organs", [])
        # Separate buffs and treasures from organs
        buffs = []
        treasures = []
        for organ in organs:
            if organ.get("sub_type") == 1:  # 1=宝箱
                treasures.append(organ)
            elif organ.get("sub_type") == 2:  # 2=加速buff
                buffs.append(organ)
        buff_feat = self._extract_item_features(buffs, hero_pos)
        treasure_feat = self._extract_item_features(treasures, hero_pos)

        # Track unreachable items / 追踪不可达物品
        for buff in buffs:
            buff_pos = buff["pos"]
            # Check if this buff is reachable
            if not self._can_reach_position(hero_pos, buff_pos, map_info):
                # Add to unreachable list if not already there
                pos_key = (int(buff_pos["x"]), int(buff_pos["z"]))
                if not any(int(b["x"]) == pos_key[0] and int(b["z"]) == pos_key[1] for b in self.unreachable_buffs):
                    self.unreachable_buffs.append(buff_pos.copy())
        
        for treasure in treasures:
            treasure_pos = treasure["pos"]
            # Check if this treasure is reachable
            if not self._can_reach_position(hero_pos, treasure_pos, map_info):
                # Add to unreachable list if not already there
                pos_key = (int(treasure_pos["x"]), int(treasure_pos["z"]))
                if not any(int(t["x"]) == pos_key[0] and int(t["z"]) == pos_key[1] for t in self.unreachable_treasures):
                    self.unreachable_treasures.append(treasure_pos.copy())
        
        # Remove items that are now reachable or picked up
        self.unreachable_buffs = [
            b for b in self.unreachable_buffs
            if not any(b["x"] == buff["pos"]["x"] and b["z"] == buff["pos"]["z"] for buff in buffs)
        ]
        self.unreachable_treasures = [
            t for t in self.unreachable_treasures
            if not any(t["x"] == treasure["pos"]["x"] and t["z"] == treasure["pos"]["z"] for treasure in treasures)
        ]
        
        # Dead end detection / 死胡同检测
        is_dead_end, escape_dir = self._detect_dead_end(hero_pos, map_info)
        is_exit_blocked = False
        monster_distance = float('inf')
        escape_direction = None
        
        if is_dead_end:
            self.stuck_count += 1
            # Check if exit is blocked by monsters
            is_exit_blocked, monster_distance = self._is_exit_blocked_by_monster(hero_pos, escape_dir, monsters)
            # Find escape direction
            escape_direction = self._find_escape_direction(hero_pos, map_info)
        else:
            self.stuck_count = 0
            escape_direction = None
            # Save current position as safe
            self.last_safe_position = hero_pos.copy()
        
        # Update attributes for agent access
        self.is_exit_blocked = is_exit_blocked
        self.monster_distance = monster_distance
        self.escape_direction = escape_direction

        # Local map features (441D for 21x21) / 局部地图特征
        # Use BFS distance features instead of raw map
        map_feat = self._calculate_bfs_features(hero_pos, map_info)

        # Wall distance feature / 墙体距离特征
        wall_dist = self._calculate_wall_distance(map_info, hero_pos)
        wall_dist_norm = _norm(wall_dist, MAX_WALL_DIST)
        wall_feat = np.array([wall_dist_norm], dtype=np.float32)

        # Flash utility feature / 闪现效用特征
        flash_utility = self._calculate_flash_utility(hero_pos, monsters, map_info)
        flash_feat = np.array([flash_utility], dtype=np.float32)

        # Action history feature / 动作历史特征
        action_history = np.zeros(16, dtype=np.float32)
        if last_action != -1:
            # 确保动作索引在有效范围内
            if last_action < 16:
                action_history[last_action] = 1.0

        # Exploration feature / 探索特征
        # Track visited positions
        pos_key = (int(hero_pos["x"]), int(hero_pos["z"]))  # 1x1 grid for more granular exploration
        self.visited_positions.add(pos_key)
        exploration_ratio = len(self.visited_positions) / (MAP_SIZE * MAP_SIZE)  # 1x1 grid
        exploration_feat = np.array([exploration_ratio], dtype=np.float32)

        # Legal action mask (16D) / 合法动作掩码
        legal_action = [1] * 16
        if isinstance(legal_act_raw, list) and legal_act_raw:
            if isinstance(legal_act_raw[0], bool):
                for j in range(min(16, len(legal_act_raw))):
                    legal_action[j] = int(legal_act_raw[j])
            else:
                valid_set = {int(a) for a in legal_act_raw if int(a) < 16}
                legal_action = [1 if j in valid_set else 0 for j in range(16)]

        if sum(legal_action) == 0:
            legal_action = [1] * 16

        # Progress features (2D) / 进度特征
        step_norm = _norm(self.step_no, self.max_step)
        survival_ratio = step_norm
        progress_feat = np.array([step_norm, survival_ratio], dtype=np.float32)

        # Monster behavior prediction features (6D) / 怪物行为预测特征
        monster_behavior_feat = self._predict_monster_behavior(monsters, hero_pos)
        monster_behavior_feat = np.array(monster_behavior_feat, dtype=np.float32)

        # Path utility features (4D) / 路径效用特征
        path_utility_feat = self._calculate_path_utility(hero_pos, monsters, map_info)
        path_utility_feat = np.array(path_utility_feat, dtype=np.float32)

        # Item value features (2D) / 物品价值特征
        # Calculate value of nearest buff and treasure
        buff_value = 0.0
        if buffs:
            nearest_buff_dist = min([np.sqrt((hero_pos["x"] - b["pos"]["x"]) ** 2 + (hero_pos["z"] - b["pos"]["z"]) ** 2) for b in buffs])
            if nearest_buff_dist < 10.0:
                buff_value = 1.0 - _norm(nearest_buff_dist, 10.0)

        treasure_value = 0.0
        if treasures:
            nearest_treasure_dist = min([np.sqrt((hero_pos["x"] - t["pos"]["x"]) ** 2 + (hero_pos["z"] - t["pos"]["z"]) ** 2) for t in treasures])
            if nearest_treasure_dist < 15.0:
                treasure_value = 1.0 - _norm(nearest_treasure_dist, 15.0)

        item_value_feat = np.array([buff_value, treasure_value], dtype=np.float32)

        # Update cached item positions
        for treasure in treasures:
            treasure_pos = (int(treasure["pos"]["x"]), int(treasure["pos"]["z"]))
            self.cached_treasures.add(treasure_pos)

        for buff in buffs:
            buff_pos = (int(buff["pos"]["x"]), int(buff["pos"]["z"]))
            self.cached_buffs.add(buff_pos)

        # Remove picked treasures from cache
        if "picked_treasure" in env_obs and env_obs["picked_treasure"]:
            # Remove all current treasures from cache (assuming they were picked)
            for treasure in treasures:
                treasure_pos = (int(treasure["pos"]["x"]), int(treasure["pos"]["z"]))
                if treasure_pos in self.cached_treasures:
                    self.cached_treasures.remove(treasure_pos)

        # Cached items feature (2D) / 缓存物品特征
        # Distance to nearest cached treasure and buff
        cached_treasure_dist = float('inf')
        cached_buff_dist = float('inf')

        if self.cached_treasures:
            for treasure_pos in self.cached_treasures:
                dist = np.sqrt((hero_pos["x"] - treasure_pos[0]) ** 2 + (hero_pos["z"] - treasure_pos[1]) ** 2)
                if dist < cached_treasure_dist:
                    cached_treasure_dist = dist

        if self.cached_buffs:
            for buff_pos in self.cached_buffs:
                dist = np.sqrt((hero_pos["x"] - buff_pos[0]) ** 2 + (hero_pos["z"] - buff_pos[1]) ** 2)
                if dist < cached_buff_dist:
                    cached_buff_dist = dist

        # Normalize distances
        cached_treasure_dist_norm = _norm(cached_treasure_dist, MAP_SIZE) if cached_treasure_dist < float('inf') else 1.0
        cached_buff_dist_norm = _norm(cached_buff_dist, MAP_SIZE) if cached_buff_dist < float('inf') else 1.0

        cached_items_feat = np.array([cached_treasure_dist_norm, cached_buff_dist_norm], dtype=np.float32)

        # Escape direction features (4D) / 逃脱方向特征
        escape_feat = np.zeros(4, dtype=np.float32)
        if escape_direction is not None:
            dx, dz = escape_direction
            if dx > 0:
                escape_feat[0] = 1.0  # Right
            elif dx < 0:
                escape_feat[1] = 1.0  # Left
            if dz > 0:
                escape_feat[2] = 1.0  # Up
            elif dz < 0:
                escape_feat[3] = 1.0  # Down
        
        # Dead end exit blocked feature / 死胡同出口被堵住特征
        dead_end_blocked_feat = np.array([
            1.0 if is_exit_blocked else 0.0,
            _norm(monster_distance, 10.0) if is_exit_blocked else 0.0
        ], dtype=np.float32)
        
        # Unreachable item features / 不可达物品特征
        # Direction features (4D) / 方向特征
        unreachable_dir_feat = np.zeros(4, dtype=np.float32)
        # Distance features (2D) / 距离特征
        unreachable_dist_feat = np.zeros(2, dtype=np.float32)  # [distance to nearest unreachable treasure, distance to nearest unreachable buff]
        
        # Find nearest unreachable treasure
        nearest_treasure_dist = float('inf')
        nearest_treasure_dir = None
        for t in self.unreachable_treasures:
            dist = np.sqrt((hero_pos["x"] - t["x"]) ** 2 + (hero_pos["z"] - t["z"]) ** 2)
            if dist < nearest_treasure_dist:
                nearest_treasure_dist = dist
                dx = t["x"] - hero_pos["x"]
                dz = t["z"] - hero_pos["z"]
                if abs(dx) > abs(dz):
                    nearest_treasure_dir = ("horizontal", 1 if dx > 0 else 0)
                else:
                    nearest_treasure_dir = ("vertical", 2 if dz > 0 else 3)
        
        # Find nearest unreachable buff
        nearest_buff_dist = float('inf')
        nearest_buff_dir = None
        for b in self.unreachable_buffs:
            dist = np.sqrt((hero_pos["x"] - b["x"]) ** 2 + (hero_pos["z"] - b["z"]) ** 2)
            if dist < nearest_buff_dist:
                nearest_buff_dist = dist
                dx = b["x"] - hero_pos["x"]
                dz = b["z"] - hero_pos["z"]
                if abs(dx) > abs(dz):
                    nearest_buff_dir = ("horizontal", 1 if dx > 0 else 0)
                else:
                    nearest_buff_dir = ("vertical", 2 if dz > 0 else 3)
        
        # Set direction feature (prioritize treasure)
        if nearest_treasure_dir is not None:
            unreachable_dir_feat[nearest_treasure_dir[1]] = 1.0
        elif nearest_buff_dir is not None:
            unreachable_dir_feat[nearest_buff_dir[1]] = 1.0
        
        # Set distance features
        if nearest_treasure_dist < float('inf'):
            unreachable_dist_feat[0] = _norm(nearest_treasure_dist, 50.0)  # Normalize distance to 50
        if nearest_buff_dist < float('inf'):
            unreachable_dist_feat[1] = _norm(nearest_buff_dist, 50.0)  # Normalize distance to 50

        # 10-step position feature / 10步之前的位置特征
        ten_step_position_feat = np.array([0.0, 0.0], dtype=np.float32)
        if len(self.position_history) >= 10:
            ten_step_pos = self.position_history[0]
            # Normalize position
            ten_step_position_feat[0] = ten_step_pos[0] / MAP_SIZE
            ten_step_position_feat[1] = ten_step_pos[1] / MAP_SIZE

        feature = np.concatenate(
            [
                hero_feat,
            monster_feats[0],
            monster_feats[1],
            buff_feat,
            treasure_feat,
            map_feat,
            wall_feat,
            flash_feat,
            action_history,
            exploration_feat,
            np.array(legal_action, dtype=np.float32),
            progress_feat,
            monster_behavior_feat,
            path_utility_feat,
            item_value_feat,
            escape_feat,
            dead_end_blocked_feat,  # 添加死胡同出口被堵住特征
            unreachable_dir_feat,
            unreachable_dist_feat,
            ten_step_position_feat,  # 添加10步之前的位置特征
            cached_items_feat,  # 添加缓存物品特征
        ]
        )

        # Step reward / 即时奖励
        cur_min_dist_norm = 1.0
        for m_feat in monster_feats:
            if m_feat[0] > 0:
                cur_min_dist_norm = min(cur_min_dist_norm, m_feat[4])

        # Base rewards
        survive_reward = 0.1  # Increased for longer survival
        move_reward = 0.0
        
        # Movement reward / 移动奖励
        if self.last_position is not None:
            move_dist = np.sqrt(
                (hero_pos["x"] - self.last_position["x"]) ** 2 + 
                (hero_pos["z"] - self.last_position["z"]) ** 2
            )
            if move_dist > 0.1:
                move_reward = 0.05  # Increased to encourage more movement

        # Direction-based reward shaping / 基于方向的奖励塑形
        direction_reward = 0.0
        
        # Priority 1: Move towards treasure
        if treasures:
            nearest_treasure = None
            min_treasure_dist = float('inf')
            for treasure in treasures:
                dist = np.sqrt(
                    (hero_pos["x"] - treasure["pos"]["x"]) ** 2 + 
                    (hero_pos["z"] - treasure["pos"]["z"]) ** 2
                )
                if dist < min_treasure_dist:
                    min_treasure_dist = dist
                    nearest_treasure = treasure
            
            if nearest_treasure and min_treasure_dist < 20.0:
                # Calculate direction to treasure
                dir_x = nearest_treasure["pos"]["x"] - hero_pos["x"]
                dir_z = nearest_treasure["pos"]["z"] - hero_pos["z"]
                dir_mag = np.sqrt(dir_x**2 + dir_z**2)
                if dir_mag > 0:
                    # Check if last move was in direction of treasure
                    if self.last_position is not None:
                        move_dir_x = hero_pos["x"] - self.last_position["x"]
                        move_dir_z = hero_pos["z"] - self.last_position["z"]
                        move_mag = np.sqrt(move_dir_x**2 + move_dir_z**2)
                        if move_mag > 0:
                            # Dot product to check alignment
                            dot_product = (dir_x * move_dir_x + dir_z * move_dir_z) / (dir_mag * move_mag)
                            if dot_product > 0.5:  # Moving towards treasure
                                direction_reward += 0.1
        
        # Priority 2: Move towards buff if no treasure
        elif buffs:
            nearest_buff = None
            min_buff_dist = float('inf')
            for buff in buffs:
                dist = np.sqrt(
                    (hero_pos["x"] - buff["pos"]["x"]) ** 2 + 
                    (hero_pos["z"] - buff["pos"]["z"]) ** 2
                )
                if dist < min_buff_dist:
                    min_buff_dist = dist
                    nearest_buff = buff
            
            if nearest_buff and min_buff_dist < 15.0:
                # Calculate direction to buff
                dir_x = nearest_buff["pos"]["x"] - hero_pos["x"]
                dir_z = nearest_buff["pos"]["z"] - hero_pos["z"]
                dir_mag = np.sqrt(dir_x**2 + dir_z**2)
                if dir_mag > 0:
                    # Check if last move was in direction of buff
                    if self.last_position is not None:
                        move_dir_x = hero_pos["x"] - self.last_position["x"]
                        move_dir_z = hero_pos["z"] - self.last_position["z"]
                        move_mag = np.sqrt(move_dir_x**2 + move_dir_z**2)
                        if move_mag > 0:
                            # Dot product to check alignment
                            dot_product = (dir_x * move_dir_x + dir_z * move_dir_z) / (dir_mag * move_mag)
                            if dot_product > 0.5:  # Moving towards buff
                                direction_reward += 0.08
        
        # Priority 3: Move away from monsters
        elif monsters and any(m.get("is_in_view", 0) for m in monsters):
            # Find nearest monster
            nearest_monster = None
            min_monster_dist = float('inf')
            for monster in monsters:
                if monster.get("is_in_view", 0):
                    dist = np.sqrt(
                        (hero_pos["x"] - monster["pos"]["x"]) ** 2 + 
                        (hero_pos["z"] - monster["pos"]["z"]) ** 2
                    )
                    if dist < min_monster_dist:
                        min_monster_dist = dist
                        nearest_monster = monster
            
            if nearest_monster and min_monster_dist < 20.0:
                # Calculate direction away from monster
                dir_x = hero_pos["x"] - nearest_monster["pos"]["x"]
                dir_z = hero_pos["z"] - nearest_monster["pos"]["z"]
                dir_mag = np.sqrt(dir_x**2 + dir_z**2)
                if dir_mag > 0:
                    # Check if last move was away from monster
                    if self.last_position is not None:
                        move_dir_x = hero_pos["x"] - self.last_position["x"]
                        move_dir_z = hero_pos["z"] - self.last_position["z"]
                        move_mag = np.sqrt(move_dir_x**2 + move_dir_z**2)
                        if move_mag > 0:
                            # Dot product to check alignment
                            dot_product = (dir_x * move_dir_x + dir_z * move_dir_z) / (dir_mag * move_mag)
                            if dot_product > 0.5:  # Moving away from monster
                                direction_reward += 0.12
        
        # Priority 4: Explore unvisited areas
        else:
            # Check if current position is new
            if pos_key not in self.visited_positions:
                direction_reward += 0.15

        # Smooth distance-based monster penalty / 平滑的基于距离的怪物惩罚
        monster_penalty = 0.0
        for m_feat in monster_feats:
            if m_feat[0] > 0:
                # Smooth penalty as monster gets closer
                distance = (1.0 - m_feat[4]) * MAP_SIZE * 1.41
                if distance < 15.0:
                    # Exponential penalty for closer distances
                    monster_penalty -= 0.05 * (1.0 - (distance / 15.0)) ** 2

        # Moving towards monster penalty / 朝向怪物移动的惩罚
        moving_towards_monster_penalty = 0.0
        if self.last_position is not None and monsters:
            move_dir_x = hero_pos["x"] - self.last_position["x"]
            move_dir_z = hero_pos["z"] - self.last_position["z"]
            move_mag = np.sqrt(move_dir_x**2 + move_dir_z**2)
            
            if move_mag > 0.1:
                for monster in monsters:
                    if monster.get("is_in_view", 0):
                        # Calculate direction to monster
                        monster_dir_x = monster["pos"]["x"] - hero_pos["x"]
                        monster_dir_z = monster["pos"]["z"] - hero_pos["z"]
                        monster_dir_mag = np.sqrt(monster_dir_x**2 + monster_dir_z**2)
                        
                        if monster_dir_mag > 0:
                            # Check if moving towards monster
                            dot_product = (move_dir_x * monster_dir_x + move_dir_z * monster_dir_z) / (move_mag * monster_dir_mag)
                            if dot_product > 0.7:  # Moving towards monster
                                moving_towards_monster_penalty -= 0.1

        # Smooth collision penalty / 平滑的撞墙惩罚
        collision_penalty = 0.0
        if self._detect_collision(hero_pos):
            self.collision_count += 1
            # Smooth increasing penalty for repeated collisions
            collision_penalty = -0.1 * (1.0 + min(self.collision_count / 10, 3.0))

        # Smooth wall penalty / 平滑的墙体惩罚
        wall_penalty = 0.0
        if wall_dist < 3.0:
            # Exponential penalty as wall gets closer
            wall_penalty = -0.05 * (1.0 - (wall_dist / 3.0)) ** 2

        # Pickup reward / 拾取奖励
        pickup_reward = 0.0
        if "picked_buff" in env_obs and env_obs["picked_buff"]:
            pickup_reward += 2.0  # Balanced reward for buff collection
        if "picked_treasure" in env_obs and env_obs["picked_treasure"]:
            pickup_reward += 3.0  # Balanced reward for treasure collection

        # First-seen treasure reward / 初次看见宝箱奖励
        first_seen_treasure_reward = 0.0
        if organs:
            for organ in organs:
                if organ.get("sub_type") == 1:  # 1=宝箱
                    treasure_pos = (organ.get("pos").get("x"), organ.get("pos").get("z"))
                    if treasure_pos not in self.seen_treasures:
                        self.seen_treasures.add(treasure_pos)
                        first_seen_treasure_reward += 1.0  # 初次看见宝箱的奖励

        # Anti-grinding reward / 防磨蹭奖励
        anti_grinding_penalty = 0.0
        # Update position history for anti-grinding
        self.position_history.append((hero_pos["x"], hero_pos["z"]))
        # Keep only last 10 positions
        if len(self.position_history) > 10:
            self.position_history.pop(0)
        
        # Track continuous same positions
        current_pos = (hero_pos["x"], hero_pos["z"])
        if self.last_position == current_pos:
            self.continuous_same_position_count += 1
        else:
            self.continuous_same_position_count = 0
        self.last_position = current_pos
        
        # Track collision directions
        # Check if the agent is colliding with a wall
        # This is a simplified check - in practice, we'd need to analyze the map
        # For now, we'll track directions that result in no movement
        if self.continuous_same_position_count > 0 and self.last_action != -1:
            # Convert last action to direction
            direction = self.last_action % 8  # 0-7 are movement directions
            self.collision_directions.add(direction)
        # Check if we have at least 10 positions
        if len(self.position_history) == 10:
            # Calculate distance between current position and position 10 steps ago
            current_pos = self.position_history[-1]
            ten_steps_ago_pos = self.position_history[0]
            dist = np.sqrt(
                (current_pos[0] - ten_steps_ago_pos[0]) ** 2 + 
                (current_pos[1] - ten_steps_ago_pos[1]) ** 2
            )
            if dist < 5.0:
                anti_grinding_penalty -= 0.2  # 防磨蹭惩罚（增加到0.2）

        # Flash usage reward / 闪现使用奖励
        flash_reward = 0.0
        
        # Check if flash was just used
        flash_just_used = "used_flash" in env_obs and env_obs["used_flash"]
        
        if flash_just_used:
            # Record state before flash
            if not self.flash_used_this_episode:
                self.flash_used_this_episode = True
                self.flash_position_before = (hero_pos["x"], hero_pos["z"])
                self.min_monster_dist_before_flash = cur_min_dist_norm * MAP_SIZE * 1.41
                self.flash_steps_count = 0
            
            # Small immediate reward for using flash (encourages action)
            flash_reward += 0.5
        
        # Track steps since flash
        if self.flash_used_this_episode:
            self.flash_steps_count += 1
            
            # Calculate current minimum monster distance
            current_min_monster_dist = float('inf')
            for m_feat in monster_feats:
                if m_feat[0] > 0:  # Monster is in view
                    current_min_monster_dist = min(current_min_monster_dist, m_feat[4] * MAP_SIZE * 1.41)
            
            # Update minimum distance after flash
            if current_min_monster_dist < self.min_monster_dist_after_flash:
                self.min_monster_dist_after_flash = current_min_monster_dist
            
            # Reward 1: Improved safety after flash (delayed reward)
            if self.flash_steps_count <= 10:  # Within 10 steps after flash
                if current_min_monster_dist > self.min_monster_dist_before_flash:
                    # Successfully increased distance from monsters
                    safety_improvement = (current_min_monster_dist - self.min_monster_dist_before_flash) / MAP_SIZE
                    flash_reward += safety_improvement * 2.0  # Reward for getting safer
            
            # Reward 2: Long-term survival bonus (gradual reward)
            if self.flash_steps_count <= 20:
                flash_reward += 0.1  # Small reward for each step survived after flash
            
            # Reward 3: Reached safe area (distance > 15 from all monsters)
            if current_min_monster_dist > 15.0 and self.flash_steps_count <= 10:
                flash_reward += 3.0  # Large reward for reaching safety
            
            # Penalty 1: Flash was ineffective (still in danger after 5 steps)
            if self.flash_steps_count == 5 and current_min_monster_dist < 8.0:
                flash_reward -= 2.0  # Penalty for ineffective flash
            
            # Penalty 2: Flash into wall or out of bounds
            if self.flash_steps_count == 1:
                dist_moved = np.sqrt(
                    (hero_pos["x"] - self.flash_position_before[0]) ** 2 + 
                    (hero_pos["z"] - self.flash_position_before[1]) ** 2
                )
                if dist_moved < 5.0:  # Didn't move much (likely hit wall)
                    flash_reward -= 3.0  # Large penalty for bad flash

        # Exploration reward / 探索奖励
        exploration_reward = 0.0
        if pos_key not in self.visited_positions:
            exploration_reward = 0.05  # Reward for visiting new areas

        self.last_min_monster_dist_norm = cur_min_dist_norm
        self.last_position = hero_pos.copy()
        self.last_action = last_action

        total_reward = (
            survive_reward + 
            move_reward + 
            direction_reward +
            monster_penalty + 
            moving_towards_monster_penalty +
            collision_penalty + 
            wall_penalty + 
            pickup_reward +
            first_seen_treasure_reward +
            anti_grinding_penalty +
            flash_reward +
            exploration_reward
        )
        reward = [total_reward]

        return feature, legal_action, reward
