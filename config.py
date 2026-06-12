import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "models")
IMAGE_MODEL_DIR = os.path.join(MODEL_DIR, "image")
LAB_MODEL_DIR = os.path.join(MODEL_DIR, "lab")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}
MAX_CONTENT_LENGTH = 20 * 1024 * 1024

N_RINGS = 4
N_KEEP_FEATURES = 50

# Lab 模型尽量对齐 MATLAB: rng(42, 'twister')
# 注意：Python 和 MATLAB 的随机划分不会完全一致，但固定为 42 可减少差异。
RANDOM_STATE = 42

IMAGE_MODELS = ["PLSR", "SVR", "RF", "NN", "CNN"]
LAB_MODELS = ["Linear", "SVR", "RF", "NN"]
TARGETS = ["TSS", "TA"]
LAB_TIME_POINTS = [0, 2, 4, 6]
MATURITY_LEVELS = list(range(1, 8))

# 如果前端选择 auto，后端默认使用的工程推荐模型
DEFAULT_IMAGE_MODEL = "RF"
DEFAULT_LAB_MODEL = "RF"
