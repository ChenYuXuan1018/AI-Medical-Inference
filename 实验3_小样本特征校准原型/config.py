# -*- coding: utf-8 -*-
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

REAL_DATA_DIR = ""  # 留空使用合成数据

# -------------------- Episode 设定 --------------------
N_WAY = 5
N_SHOT = 1
N_QUERY = 15
IMG_SIZE = 84
IN_CHANNELS = 3

# 合成数据集规模
SYNTH_TRAIN_CLASSES = 60
SYNTH_VAL_CLASSES = 20
SYNTH_TEST_CLASSES = 20
SYNTH_PER_CLASS = 20

# -------------------- 训练超参数 --------------------
EPISODES = 100           # 100 轮足够出好图，有 GPU 跑很快
VAL_EVERY = 20
LR = 1e-3
INNER_LR = 0.05
INNER_STEPS = 2
WEIGHT_DECAY = 5e-4
LAMBDA_ALIGN = 0.1
SEED = 42

DEVICE = "cuda"          # 必须改成 cuda

USE_CALIBRATION = True
CALIBRATION_MODE = "mean_var"