import os
import pathlib
import torch

# Explicitly set PyTorch threading to match the 4 physical cores of the i5-8265U CPU
# to avoid oversubscription slowdowns on hyperthreaded 4c/8t chips.
torch.set_num_threads(4)

# Path configuration
PROJECT_ROOT = pathlib.Path(__file__).parent.resolve()
DATA_DIR = PROJECT_ROOT / "data"
RAW_IMAGES_DIR = DATA_DIR / "raw" / "images"
ANNOTATIONS_FILE = DATA_DIR / "raw" / "annotations" / "instances_attributes_val2020.json"
PROCESSED_DIR = DATA_DIR / "processed"
FAISS_INDEX_PATH = PROCESSED_DIR / "faiss_index.bin"
SQLITE_DB_PATH = PROCESSED_DIR / "attributes.db"
ID_MAPPING_PATH = PROCESSED_DIR / "id_mapping.json"

# Make sure processed directory exists
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Hardware & Model Settings
DEVICE = "cpu"  # Strictly CPU-only per hardware specification (no CUDA)
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"  # ViT-B/32 (~150M params) optimized for i5 CPU
N_IMAGES_TARGET = 500  # Default target dataset size
BATCH_SIZE = 8  # Keep batch size modest (8-16) to minimize CPU memory pressure
RANDOM_SEED = 42          # for deterministic subsampling, required by Section 6 reproducibility
CROP_PADDING = 0.08       # 8% padding around garment bbox when cropping, per Step 3
TOP_K_DEFAULT = 10        # default number of results returned by the retriever
CHECKPOINT_INTERVAL = 20   # Checkpoint/save FAISS and mappings every N images to optimize disk I/O


# Scoring Weights for Hybrid Retrieval
WEIGHT_STRUCTURED = 0.5  # Weight for garment (category + color) crop matches
WEIGHT_SCENE = 0.2       # Weight for scene/environment match
WEIGHT_DENSE = 0.3       # Weight for dense CLIP cosine similarity

# Vocabularies for Zero-Shot Classification
COLOR_VOCAB = [
    "red", "blue", "yellow", "green", "black", "white", 
    "grey", "brown", "orange", "purple", "pink", "beige"
]

CATEGORY_VOCAB = [
    "blazer", "button-down shirt", "t-shirt", "hoodie", 
    "coat/outerwear", "tie", "dress", "pants", "skirt"
]

SCENE_VOCAB = [
    "office", "urban street", "park", "home interior"
]

# Query synonym mapping to canonical vocabularies
COLOR_SYNONYMS = {
    "navy": "blue",
    "maroon": "red",
    "olive": "green",
    "cream": "beige",
    "khaki": "beige",
    "charcoal": "grey",
    "gray": "grey",
    "tan": "brown",
    "gold": "yellow",
    "silver": "grey",
    "crimson": "red",
    "scarlet": "red",
    "indigo": "blue",
    "teal": "green",
    "mustard": "yellow"
}

CATEGORY_SYNONYMS = {
    "jacket": "coat/outerwear",
    "raincoat": "coat/outerwear",
    "outerwear": "coat/outerwear",
    "sweater": "hoodie",
    "jumper": "hoodie",
    "sweatshirt": "hoodie",
    "trousers": "pants",
    "jeans": "pants",
    "necktie": "tie",
    "suit jacket": "blazer",
    "shirt": "button-down shirt",
    "tee": "t-shirt",
    "gown": "dress",
    "frock": "dress"
}

SCENE_SYNONYMS = {
    "workplace": "office",
    "work": "office",
    "street": "urban street",
    "city": "urban street",
    "sidewalk": "urban street",
    "bench": "park",
    "outdoor": "park",
    "garden": "park",
    "home": "home interior",
    "house": "home interior",
    "living room": "home interior",
    "indoor": "home interior"
}
