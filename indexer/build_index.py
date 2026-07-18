import os
import json
import sqlite3
import logging
import time
from pathlib import Path
import numpy as np
import faiss
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

import config
from indexer.load_annotations import load_subsampled_annotations
from indexer.crop_garments import crop_garment_instances
from indexer.classify_crop import CropClassifier
from indexer.classify_scene import SceneClassifier
from indexer.embed_image import ImageEmbedder

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def init_db(db_path: Path):
    """
    Initializes the SQLite database with the images and garments tables and necessary indexes.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Enable foreign keys
    cursor.execute("PRAGMA foreign_keys = ON;")
    
    # Images table: image-level metadata and scene tag
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS images (
        image_id TEXT PRIMARY KEY,
        file_path TEXT NOT NULL,
        scene TEXT NOT NULL,
        scene_confidence REAL NOT NULL
    )
    """)
    
    # Garments table: garment-level crops zero-shot labels
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS garments (
        garment_id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_id TEXT NOT NULL,
        annotation_id INTEGER,
        category TEXT NOT NULL,
        category_confidence REAL NOT NULL,
        color TEXT NOT NULL,
        color_confidence REAL NOT NULL,
        bbox TEXT NOT NULL, -- JSON string representation of bbox [x, y, w, h]
        FOREIGN KEY (image_id) REFERENCES images(image_id) ON DELETE CASCADE
    )
    """)
    
    # Indexes to stay fast at 1M rows (scalability claim, Section 6)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_images_scene ON images(scene)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_garments_cat_color ON garments(category, color)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_garments_image_id ON garments(image_id)")
    
    conn.commit()
    conn.close()

def load_or_create_faiss_index(index_path: Path, dimension: int = 512) -> faiss.Index:
    """
    Loads an existing FAISS IndexFlatIP index or creates a new one.
    """
    if index_path.exists():
        logger.info(f"Loading existing FAISS index from {index_path}")
        return faiss.read_index(str(index_path))
    else:
        logger.info(f"Creating new FAISS IndexFlatIP index with dimension {dimension}")
        return faiss.IndexFlatIP(dimension)

def build_fashion_index():
    """
    Main orchestration logic to load dataset, crop garments, classify crop attributes & scene,
    compute global image embeddings, and save the indexed data in FAISS + SQLite.
    """
    # 1. Initialize DB and paths
    init_db(config.SQLITE_DB_PATH)
    
    # 2. Load subsampled dataset (Step 2)
    try:
        subsampled_dataset = load_subsampled_annotations()
    except Exception as e:
        logger.error(f"Error loading subsampled annotations: {e}")
        return
        
    # 3. Load existing index state (for resumability/idempotency, Step 6)
    faiss_index = load_or_create_faiss_index(config.FAISS_INDEX_PATH)
    
    id_mappings = []
    if config.ID_MAPPING_PATH.exists():
        logger.info(f"Loading existing ID mappings from {config.ID_MAPPING_PATH}")
        with open(config.ID_MAPPING_PATH, "r") as f:
            id_mappings = json.load(f)
            
    # Check mapping consistency with FAISS
    if len(id_mappings) != faiss_index.ntotal:
        logger.warning(
            f"Consistency warning: ID mappings length ({len(id_mappings)}) "
            f"does not match FAISS index size ({faiss_index.ntotal}). Re-syncing FAISS index..."
        )
        min_len = min(len(id_mappings), faiss_index.ntotal)
        id_mappings = id_mappings[:min_len]
        
        # Reconstruct FAISS index to match min_len
        new_index = faiss.IndexFlatIP(512)
        if min_len > 0:
            reconstructed_vectors = []
            for idx in range(min_len):
                reconstructed_vectors.append(faiss_index.reconstruct(idx))
            new_index.add(np.array(reconstructed_vectors, dtype=np.float32))
        faiss_index = new_index
        faiss.write_index(faiss_index, str(config.FAISS_INDEX_PATH))
        with open(config.ID_MAPPING_PATH, "w") as f:
            json.dump(id_mappings, f, indent=2)

    # Check indexed image_ids in DB
    conn = sqlite3.connect(config.SQLITE_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT image_id FROM images")
    db_image_ids = {row[0] for row in cursor.fetchall()}
    conn.close()
    
    mapping_image_ids = {item["image_id"] for item in id_mappings}
    
    # Handle DB vs mapping inconsistencies
    in_db_but_not_mapping = db_image_ids - mapping_image_ids
    in_mapping_but_not_db = mapping_image_ids - db_image_ids
    
    if in_db_but_not_mapping or in_mapping_but_not_db:
        logger.warning("Inconsistent DB and mapping states detected. Repairing...")
        conn = sqlite3.connect(config.SQLITE_DB_PATH)
        cursor = conn.cursor()
        
        # Delete from DB what is not in FAISS mapping
        for bad_id in in_db_but_not_mapping:
            cursor.execute("DELETE FROM garments WHERE image_id = ?", (bad_id,))
            cursor.execute("DELETE FROM images WHERE image_id = ?", (bad_id,))
        conn.commit()
        conn.close()
        
        # Rebuild FAISS and mappings excluding what is not in DB
        clean_mappings = []
        clean_vectors = []
        for idx, item in enumerate(id_mappings):
            if item["image_id"] not in in_mapping_but_not_db:
                clean_mappings.append(item)
                clean_vectors.append(faiss_index.reconstruct(idx))
                
        new_index = faiss.IndexFlatIP(512)
        if clean_vectors:
            new_index.add(np.array(clean_vectors, dtype=np.float32))
        faiss_index = new_index
        id_mappings = clean_mappings
        
        # Save clean state
        faiss.write_index(faiss_index, str(config.FAISS_INDEX_PATH))
        with open(config.ID_MAPPING_PATH, "w") as f:
            json.dump(id_mappings, f, indent=2)
            
        db_image_ids = db_image_ids - in_db_but_not_mapping
        mapping_image_ids = mapping_image_ids - in_mapping_but_not_db
        
    logger.info(f"Database contains {len(db_image_ids)} already indexed images.")

    # Filter out already indexed images from processing list
    images_to_process = []
    for img_id, img_data in subsampled_dataset.items():
        if img_id not in db_image_ids:
            images_to_process.append(img_data)
            
    if not images_to_process:
        logger.info("All selected images are already indexed. Nothing to do!")
        return

    logger.info(f"Need to process {len(images_to_process)} images.")

    # 4. Load Models
    logger.info(f"Loading CLIP model and processor: {config.CLIP_MODEL_NAME} on {config.DEVICE}")
    model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME).to(config.DEVICE)
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)

    # Instantiate our helper modules
    crop_classifier = CropClassifier(model, processor)
    scene_classifier = SceneClassifier(model, processor)
    image_embedder = ImageEmbedder(model, processor)

    # 5. Process remaining images
    logger.info("Starting indexing loop...")
    
    first_duration = None
    
    for i, img_data in enumerate(tqdm(images_to_process, desc="Indexing Images", unit="img")):
        img_id = str(img_data["id"])
        img_path = img_data["file_path"]
        
        # Measure duration of first item to run time estimate warning
        start_time = time.time()
        
        # Load image safely
        try:
            img = Image.open(img_path)
            img.load()
        except Exception as e:
            logger.error(f"Error loading image at {img_path}: {e}. Skipping this image.")
            continue
            
        # Global embedding
        try:
            global_emb = image_embedder.embed(img)
        except Exception as e:
            logger.error(f"Error embedding image {img_id}: {e}. Skipping.")
            continue
            
        # Scene classification
        try:
            scene_res = scene_classifier.classify(img)
        except Exception as e:
            logger.error(f"Error classifying scene for image {img_id}: {e}. Skipping.")
            continue
            
        # Crop garment instances
        try:
            crop_records = crop_garment_instances(img_path, img_data["annotations"])
            
            # Batch zero-shot classification on garment crops (significant CPU optimization)
            if crop_records:
                crop_imgs = [rec["crop_image"] for rec in crop_records]
                classifications = crop_classifier.classify_batch(crop_imgs)
            else:
                classifications = []
        except Exception as e:
            logger.error(f"Error processing crops for image {img_id}: {e}. Skipping.")
            continue

        # Save results to SQLite
        try:
            conn = sqlite3.connect(config.SQLITE_DB_PATH)
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            
            # Insert image metadata & scene
            cursor.execute(
                "INSERT INTO images (image_id, file_path, scene, scene_confidence) VALUES (?, ?, ?, ?)",
                (img_id, img_path, scene_res["scene"], scene_res["scene_confidence"])
            )
            
            # Insert crop garment classification results
            for rec, cls in zip(crop_records, classifications):
                bbox_str = json.dumps(rec["bbox"])
                cursor.execute(
                    """
                    INSERT INTO garments (image_id, annotation_id, category, category_confidence, color, color_confidence, bbox)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (img_id, rec["annotation_id"], cls["category"], cls["category_confidence"], cls["color"], cls["color_confidence"], bbox_str)
                )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"DB Error for image {img_id}: {e}. Skipping index updates.")
            continue

        # Save to FAISS index
        faiss_index.add(np.expand_dims(global_emb, axis=0))
        
        # Save to ID mapping list
        id_mappings.append({
            "image_id": img_id,
            "file_path": img_path
        })
        
        # Persist index and mappings to disk for resumability at checkpoint intervals or on the final image
        is_last = (i == len(images_to_process) - 1)
        is_checkpoint = ((i + 1) % config.CHECKPOINT_INTERVAL == 0)
        if is_checkpoint or is_last:
            try:
                faiss.write_index(faiss_index, str(config.FAISS_INDEX_PATH))
                with open(config.ID_MAPPING_PATH, "w") as f:
                    json.dump(id_mappings, f, indent=2)
                logger.debug(f"Saved checkpoint at image {i+1}/{len(images_to_process)} (mapping size: {len(id_mappings)})")
            except Exception as e:
                logger.error(f"Failed to persist index files to disk: {e}")

            
        # Estimate remaining time warning on first run
        if first_duration is None:
            first_duration = time.time() - start_time
            remaining_count = len(images_to_process) - 1
            est_seconds_left = first_duration * remaining_count
            logger.info(f"First image took {first_duration:.2f}s. Estimated time for remaining {remaining_count} images: {est_seconds_left/60:.1f} minutes.")
            if est_seconds_left > 1800: # 30 minutes
                logger.warning(
                    f"WARNING: The indexing run is estimated to take {est_seconds_left / 60:.1f} minutes on this CPU. "
                    "You might want to reduce N_IMAGES_TARGET in config.py if this is too slow."
                )

    logger.info("Indexing process completed successfully!")

if __name__ == "__main__":
    build_fashion_index()
