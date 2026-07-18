import sqlite3
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import os
import config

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
    # Load all images in the database
    conn = sqlite3.connect("data/processed/attributes.db")
    cursor = conn.cursor()
    cursor.execute("SELECT image_id, file_path FROM images")
    db_images = cursor.fetchall()
    conn.close()
    
    # Load CLIP model and processor
    model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
    
    # Precompute ensembled text features
    ensembled_features = []
    scenes = config.SCENE_VOCAB
    for scene in scenes:
        prompts = IMPROVED_SCENE_PROMPTS[scene]
        inputs = processor(text=prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_outputs = model.get_text_features(**inputs)
            text_features = text_outputs.pooler_output if not isinstance(text_outputs, torch.Tensor) else text_outputs
            norm_features = text_features / text_features.norm(dim=-1, keepdim=True)
            avg_feature = norm_features.mean(dim=0, keepdim=True)
            avg_feature = avg_feature / avg_feature.norm(dim=-1, keepdim=True)
            ensembled_features.append(avg_feature)
            
    ensembled_text_features = torch.cat(ensembled_features, dim=0) # Shape: (4, 512)
    
    office_candidates = []
    
    print("Scanning images...")
    # Loop over all images
    for idx, (image_id, file_path) in enumerate(db_images):
        if not os.path.exists(file_path):
            continue
        try:
            img = Image.open(file_path).convert("RGB")
            inputs_img = processor(images=img, return_tensors="pt")
            with torch.no_grad():
                img_outputs = model.get_image_features(**inputs_img)
                img_features = img_outputs.pooler_output if not isinstance(img_outputs, torch.Tensor) else img_outputs
                img_features = img_features / img_features.norm(dim=-1, keepdim=True)
                
                logits = (img_features @ ensembled_text_features.T) * 100.0
                probs = torch.softmax(logits, dim=-1).squeeze(0)
                
                # Check confidence of office
                office_idx = scenes.index("office")
                office_conf = probs[office_idx].item()
                pred_scene = scenes[probs.argmax().item()]
                
                office_candidates.append({
                    "image_id": image_id,
                    "file_path": file_path,
                    "office_conf": office_conf,
                    "pred_scene": pred_scene
                })
        except Exception as e:
            continue
            
    # Sort by office confidence descending
    office_candidates.sort(key=lambda x: x["office_conf"], reverse=True)
    
    print("\nTop 10 Ensembled Office Candidates:")
    for idx, c in enumerate(office_candidates[:10]):
        print(f"{idx+1}. ID: {c['image_id']} | Path: {c['file_path']} | Office Conf: {c['office_conf']:.4f} | Pred Scene: {c['pred_scene']}")

if __name__ == "__main__":
    main()
