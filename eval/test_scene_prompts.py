import os
import json
import sqlite3
import torch
import numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import config

# Define the improved multi-prompts for ensembling
IMPROVED_SCENE_PROMPTS = {
    "office": [
        "a photo taken in an office",
        "a professional workplace with desks and computers",
        "an indoor business or corporate setting"
    ],
    "urban street": [
        "a photo taken on an urban street",
        "a city street scene with buildings and roads",
        "an outdoor city sidewalk or crosswalk"
    ],
    "park": [
        "a photo taken in a park",
        "an outdoor park with trees and grass",
        "a public garden or outdoor nature park"
    ],
    "home interior": [
        "a photo taken in a home interior",
        "inside a residential house or living room",
        "an indoor domestic home environment"
    ]
}

def main():
    # 1. Fetch the top 5 images from Query 2's current dashboard results
    # We query the database to find the current top 5 images returned for the query.
    # To do this deterministically, let's load the FashionRetriever and search.
    from retriever.search import FashionRetriever
    print("Initializing FashionRetriever...")
    retriever = FashionRetriever()
    query = "Professional business attire inside a modern office."
    print(f"Running retrieval search for query: '{query}'")
    results = retriever.search(query, top_k=5)
    
    # Load CLIP model and processor
    print(f"Loading CLIP model '{config.CLIP_MODEL_NAME}' on CPU...")
    model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
    
    # 2. Precompute ensembled text embeddings (Method A: Average Embedding)
    # For each scene, we average the text features of its prompt variants, then L2-normalize.
    ensembled_features = []
    scenes = config.SCENE_VOCAB  # ["office", "urban street", "park", "home interior"]
    
    for scene in scenes:
        prompts = IMPROVED_SCENE_PROMPTS[scene]
        inputs = processor(text=prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_outputs = model.get_text_features(**inputs)
            text_features = text_outputs.pooler_output if not isinstance(text_outputs, torch.Tensor) else text_outputs
            # Normalize each variant feature
            norm_features = text_features / text_features.norm(dim=-1, keepdim=True)
            # Average the normalized features
            avg_feature = norm_features.mean(dim=0, keepdim=True)
            # Re-normalize the averaged feature
            avg_feature = avg_feature / avg_feature.norm(dim=-1, keepdim=True)
            ensembled_features.append(avg_feature)
            
    ensembled_text_features = torch.cat(ensembled_features, dim=0) # Shape: (4, 512)
    
    # 3. Precompute text embeddings for Method B: Max Score/Probability
    # We will compute similarities with all individual prompt variants, then take the max similarity for each scene.
    all_flat_prompts = []
    flat_prompt_to_scene = []
    for scene in scenes:
        for p in IMPROVED_SCENE_PROMPTS[scene]:
            all_flat_prompts.append(p)
            flat_prompt_to_scene.append(scene)
            
    inputs_flat = processor(text=all_flat_prompts, return_tensors="pt", padding=True)
    with torch.no_grad():
        text_outputs_flat = model.get_text_features(**inputs_flat)
        text_features_flat = text_outputs_flat.pooler_output if not isinstance(text_outputs_flat, torch.Tensor) else text_outputs_flat
        flat_text_features = text_features_flat / text_features_flat.norm(dim=-1, keepdim=True) # Shape: (12, 512)
        
    # 4. Process each of the 5 images
    print("\n" + "="*80)
    print("SCENE CLASSIFICATION COMPARISON FOR TOP 5 RESULTS OF QUERY 2")
    print("="*80)
    
    for rank, r in enumerate(results):
        img_id = r["image_id"]
        img_path = r["file_path"]
        db_scene = r["scene"]
        db_conf = r["scene_confidence"]
        
        # Load image
        img = Image.open(img_path).convert("RGB")
        inputs_img = processor(images=img, return_tensors="pt")
        
        with torch.no_grad():
            img_outputs = model.get_image_features(**inputs_img)
            img_features = img_outputs.pooler_output if not isinstance(img_outputs, torch.Tensor) else img_outputs
            img_features = img_features / img_features.norm(dim=-1, keepdim=True) # Shape: (1, 512)
            
            # --- Method A: Average Embedding ---
            logits_a = (img_features @ ensembled_text_features.T) * 100.0
            probs_a = torch.softmax(logits_a, dim=-1).squeeze(0)
            pred_idx_a = probs_a.argmax().item()
            scene_a = scenes[pred_idx_a]
            conf_a = probs_a[pred_idx_a].item()
            
            # --- Method B: Max Score/Similarity ---
            # Cosine similarity for each individual prompt
            sims = (img_features @ flat_text_features.T).squeeze(0) # Shape: (12,)
            # Group by scene and take the max similarity for each scene
            scene_max_sims = {}
            for scene in scenes:
                scene_max_sims[scene] = -1.0
            for idx, sim_val in enumerate(sims.tolist()):
                s = flat_prompt_to_scene[idx]
                if sim_val > scene_max_sims[s]:
                    scene_max_sims[s] = sim_val
            
            # Softmax over the max similarities
            max_sims_tensor = torch.tensor([scene_max_sims[s] for s in scenes]) * 100.0
            probs_b = torch.softmax(max_sims_tensor, dim=-1)
            pred_idx_b = probs_b.argmax().item()
            scene_b = scenes[pred_idx_b]
            conf_b = probs_b[pred_idx_b].item()
            
        print(f"\nRank {rank+1}: Image ID {img_id}")
        print(f"  Path: {os.path.basename(img_path)}")
        print(f"  Old/Current DB Scene : '{db_scene}' (conf: {db_conf:.4f})")
        print(f"  Method A (Avg Embed) : '{scene_a}' (conf: {conf_a:.4f})")
        print(f"  Method B (Max Similarity): '{scene_b}' (conf: {conf_b:.4f})")
        
        # Determine if predictions differ or confidences change
        changes = []
        if db_scene != scene_a:
            changes.append(f"Scene changed ({db_scene} -> {scene_a})")
        else:
            diff_conf = conf_a - db_conf
            changes.append(f"Confidence change: {diff_conf:+.4f}")
        print(f"  Analysis (Method A): {', '.join(changes)}")

if __name__ == "__main__":
    main()
