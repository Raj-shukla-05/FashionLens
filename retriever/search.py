import os
import json
import sqlite3
import logging
from pathlib import Path
import numpy as np
import faiss
import torch
from typing import List, Dict, Any, Tuple, Optional
from transformers import CLIPModel, CLIPProcessor

import config
from retriever.query_parser import QueryParser

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class FashionRetriever:
    """
    Implements the hybrid search scoring logic over the indexed fashion dataset,
    combining structured per-garment matches, scene tags, and global CLIP dense similarity.
    """
    def __init__(self, model: Optional[CLIPModel] = None, processor: Optional[CLIPProcessor] = None):
        self.device = config.DEVICE
        
        # Load CLIP model and processor
        if model is not None and processor is not None:
            self.model = model
            self.processor = processor
        else:
            logger.info("Initializing CLIP Model & Processor for Retriever...")
            self.model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
            
        # Instantiate the query parser
        self.parser = QueryParser(model=self.model, processor=self.processor)
        
        # Load FAISS index
        if not config.FAISS_INDEX_PATH.exists():
            raise FileNotFoundError(f"FAISS index not found at {config.FAISS_INDEX_PATH}. Please run the indexer first.")
        logger.info(f"Loading FAISS index from {config.FAISS_INDEX_PATH}")
        self.faiss_index = faiss.read_index(str(config.FAISS_INDEX_PATH))
        
        # Load ID mapping
        if not config.ID_MAPPING_PATH.exists():
            raise FileNotFoundError(f"ID mapping not found at {config.ID_MAPPING_PATH}. Please run the indexer first.")
        logger.info(f"Loading ID mappings from {config.ID_MAPPING_PATH}")
        with open(config.ID_MAPPING_PATH, "r") as f:
            self.id_mappings = json.load(f)
            
        # Verify FAISS size matches ID mapping size
        if len(self.id_mappings) != self.faiss_index.ntotal:
            logger.warning(
                f"Retriever detected inconsistency: ID mappings length ({len(self.id_mappings)}) "
                f"does not match FAISS index size ({self.faiss_index.ntotal})."
            )

    def _get_db_records(self) -> Dict[str, Dict[str, Any]]:
        """
        Fetches all images and their associated garments from SQLite.
        Returns a dictionary mapping image_id to its structured data.
        """
        if not config.SQLITE_DB_PATH.exists():
            raise FileNotFoundError(f"SQLite DB not found at {config.SQLITE_DB_PATH}. Please run the indexer first.")
            
        conn = sqlite3.connect(config.SQLITE_DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Fetch all images
        cursor.execute("SELECT image_id, file_path, scene, scene_confidence FROM images")
        images_rows = cursor.fetchall()
        
        db_records = {}
        for row in images_rows:
            img_id = row["image_id"]
            db_records[img_id] = {
                "image_id": img_id,
                "file_path": row["file_path"],
                "scene": row["scene"],
                "scene_confidence": row["scene_confidence"],
                "garments": []
            }
            
        # Fetch all garments
        cursor.execute("SELECT image_id, category, category_confidence, color, color_confidence, bbox FROM garments")
        garments_rows = cursor.fetchall()
        
        for row in garments_rows:
            img_id = row["image_id"]
            if img_id in db_records:
                db_records[img_id]["garments"].append({
                    "category": row["category"],
                    "category_confidence": row["category_confidence"],
                    "color": row["color"],
                    "color_confidence": row["color_confidence"],
                    "bbox": json.loads(row["bbox"]) if row["bbox"] else None
                })
                
        conn.close()
        return db_records

    def _calculate_structured_score(self, garments: List[Dict[str, Any]], query_pairs: List[Tuple[Optional[str], Optional[str]]]) -> float:
        """
        Computes the compositionality-aware structured match score for an image
        using bipartite matching between query requirements and image garments.
        """
        if not query_pairs:
            return 1.0  # neutral if no garment attributes were queried
            
        matched_count = 0
        temp_garments = list(garments)
        
        for q_color, q_cat in query_pairs:
            best_match_idx = -1
            for idx, g in enumerate(temp_garments):
                match_color = (q_color is None or g["color"] == q_color)
                match_cat = (q_cat is None or g["category"] == q_cat)
                if match_color and match_cat:
                    best_match_idx = idx
                    break
            if best_match_idx != -1:
                matched_count += 1
                temp_garments.pop(best_match_idx)  # Avoid reuse to solve compositionality
                
        return matched_count / len(query_pairs)

    def search(self, query: str, top_k: int = config.TOP_K_DEFAULT) -> List[Dict[str, Any]]:
        """
        Performs hybrid structured + dense search for a query.
        
        Args:
            query (str): The natural language query string.
            top_k (int): Number of top results to return.
            
        Returns:
            List[Dict[str, Any]]: List of sorted results with score details and paths.
        """
        # 1. Parse the natural language query
        parsed_query = self.parser.parse_query(query)
        logger.info(f"Parsed Query: {json.dumps(parsed_query, indent=2)}")
        
        # 2. Get dense scores for ALL images in FAISS
        # Compute query text embedding
        inputs = self.processor(text=[query], return_tensors="pt")
        with torch.no_grad():
            query_outputs = self.model.get_text_features(**inputs)
            query_features = query_outputs.pooler_output if not isinstance(query_outputs, torch.Tensor) else query_outputs
            query_features = query_features / query_features.norm(dim=-1, keepdim=True)
            query_emb = query_features.cpu().numpy().astype(np.float32)
            
        # Search FAISS for all vectors
        k_search = self.faiss_index.ntotal
        D, I = self.faiss_index.search(query_emb, k_search)
        
        # Map FAISS row index to dense score
        dense_scores = {}
        for rank_idx, row_idx in enumerate(I[0]):
            if row_idx != -1 and rank_idx < len(self.id_mappings):
                img_id = self.id_mappings[row_idx]["image_id"]
                dense_scores[img_id] = float(D[0][rank_idx])
                
        # 3. Retrieve DB records
        db_records = self._get_db_records()
        
        # 4. Compute structured and scene scores for all images
        scored_images = []
        
        query_pairs = parsed_query["garment_pairs"]
        query_scene = parsed_query["scene"]
        
        for img_id, rec in db_records.items():
            # Structured Score
            struct_score = self._calculate_structured_score(rec["garments"], query_pairs)
            
            # Scene Score
            if query_scene:
                scene_score = 1.0 if rec["scene"] == query_scene else 0.0
            else:
                scene_score = 1.0  # neutral if scene not queried
                
            # Dense score
            dense_score = dense_scores.get(img_id, 0.0)
            
            scored_images.append({
                "image_id": img_id,
                "file_path": rec["file_path"],
                "scene": rec["scene"],
                "scene_confidence": rec["scene_confidence"],
                "garments": rec["garments"],
                "structured_score": struct_score,
                "scene_score": scene_score,
                "dense_score": dense_score
            })
            
        # 5. Apply filtering & fallback logic
        # Structured candidates require strict matches:
        # - structured_score == 1.0 (if query_pairs is not empty)
        # - scene_score == 1.0 (if query_scene is not empty)
        filtered_candidates = []
        for img in scored_images:
            has_struct_match = (not query_pairs) or (img["structured_score"] == 1.0)
            has_scene_match = (not query_scene) or (img["scene_score"] == 1.0)
            if has_struct_match and has_scene_match:
                filtered_candidates.append(img)
                
        is_fallback = False
        if not filtered_candidates:
            # Empty-result fallback: rank ALL candidates using dense scores only
            logger.warning("Structured filter returned zero matches. Falling back to dense-only ranking.")
            filtered_candidates = scored_images
            is_fallback = True
            
        # 6. Score and Sort
        final_results = []
        for img in filtered_candidates:
            if is_fallback:
                # Fallback score is purely dense
                score = img["dense_score"]
            else:
                # Hybrid weighted combination
                score = (
                    config.WEIGHT_STRUCTURED * img["structured_score"] +
                    config.WEIGHT_SCENE * img["scene_score"] +
                    config.WEIGHT_DENSE * img["dense_score"]
                )
                
            img_result = img.copy()
            img_result["score"] = score
            img_result["is_fallback"] = is_fallback
            final_results.append(img_result)
            
        # Sort descending by final score
        final_results.sort(key=lambda x: x["score"], reverse=True)
        
        return final_results[:top_k]

if __name__ == "__main__":
    # Minimal script entry point for testing search
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, default="A person in a bright yellow raincoat.")
    args = parser.parse_args()
    
    retriever = FashionRetriever()
    results = retriever.search(args.query, top_k=3)
    
    print(f"\n--- Top 3 Results for Query: '{args.query}' ---")
    for idx, r in enumerate(results):
        print(f"Rank {idx+1}: Image ID {r['image_id']} (Score: {r['score']:.4f})")
        print(f"  Path: {r['file_path']}")
        print(f"  Scene: {r['scene']} (conf: {r['scene_confidence']:.2f})")
        print(f"  Garments: {len(r['garments'])} detected")
        for g in r['garments']:
            print(f"    - {g['color']} {g['category']} (conf color: {g['color_confidence']:.2f}, cat: {g['category_confidence']:.2f})")
        print()
