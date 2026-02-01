import torch

# Dataset parameters
IMAGE_SIZE = 224
NUM_CLASSES =6

# Training parameters
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Data split ratios
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Path
DATA_DIR = "data"
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
TEST_DIR = "data/test"

MODEL_SAVE_PATH = "models/chilli_disease_cnn.pth"

CLASS_NAMES = [
    "bacterial_spot",
    "cercospora_leaf_spot",
    "curl_virus",
    "healthy",
    "nutrition_deficiency",
    "white_spot"
]