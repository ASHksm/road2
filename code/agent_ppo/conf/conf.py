#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Configuration for Gorge Chase PPO.
峡谷追猎 PPO 配置。
"""


class Config:

    # Feature dimensions / 特征维度（共516维）
    FEATURES = [
        4,      # Hero features
        7,      # Monster 1 features (with direction)
        7,      # Monster 2 features (with direction)
        7,      # Buff features (with direction)
        7,      # Treasure features (with direction)
        441,    # Map features (21x21) - now BFS distances
        1,      # Wall distance feature
        1,      # Flash utility feature
        16,     # Action history feature
        1,      # Exploration feature
        16,     # Legal action mask
        2,      # Progress features
        6,      # Monster behavior prediction features
        4,      # Path utility features
        2,      # Item value features
        4,      # Escape direction features
        2,      # Dead end exit blocked features
        4,      # Unreachable item direction features
        2,      # Unreachable item distance features
        2,      # 10-step position feature  # 新增
        2,      # Cached items feature  # 新增
    ]
    FEATURE_SPLIT_SHAPE = FEATURES
    FEATURE_LEN = sum(FEATURE_SPLIT_SHAPE)
    DIM_OF_OBSERVATION = FEATURE_LEN

    # Action space / 动作空间：8个移动方向 + 8个闪现方向
    ACTION_NUM = 16

    # Value head / 价值头：单头生存奖励
    VALUE_NUM = 1

    # PPO hyperparameters / PPO 超参数
    GAMMA = 0.99
    LAMDA = 0.95
    INIT_LEARNING_RATE_START = 0.0003
    BETA_START = 0.001
    CLIP_PARAM = 0.2
    VF_COEF = 1.0
    GRAD_CLIP_RANGE = 0.5
