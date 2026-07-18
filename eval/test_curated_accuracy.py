import os
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import config

# Manually curated test set with verified ground truth based on visual inspection
# We have 3 images for Urban Street, 3 for Park, 3 for Home Interior.
# For Office, we select 3 images that represent the highest-confidence predictions,
# which are actually runway/press/studio shots since no true offices exist in the 500 subsampled set.
CURATED_TEST_SET = [
    # 1. Urban Street
    {
        "image_id": "17962",
        "file_name": "77435fc234059dcb9e0bb3d73382bcc7.jpg",
        "true_scene": "urban street",
        "visual_description": "Man walking bicycle on sidewalk in front of a graffiti-painted wall."
    },
    {
        "image_id": "12084",
        "file_name": "daa5986d4a683b547328db6dce8d7817.jpg",
        "true_scene": "urban street",
        "visual_description": "Woman standing in a narrow European-style cobblestone street with buildings."
    },
    {
        "image_id": "14915",
        "file_name": "33a7c42db78149d76d89e444a3a3ee8b.jpg",
        "true_scene": "urban street",
        "visual_description": "Woman standing outdoors in a city alleyway next to a brick wall with graffiti."
    },
    
    # 2. Park
    {
        "image_id": "9082",
        "file_name": "200801ffb2c44d46b94454f1b6a278a6.jpg",
        "true_scene": "park",
        "visual_description": "Woman standing barefoot in a grassy field with bicycles and trees behind."
    },
    {
        "image_id": "20470",
        "file_name": "0d5d5e00e589fe5641b919179794994b.jpg",
        "true_scene": "park",
        "visual_description": "Girl sitting on stone cylinders in a park/grassy field with background trees."
    },
    {
        "image_id": "11064",
        "file_name": "b0ff6edc573ce8ec7e28b608c668a19d.jpg",
        "true_scene": "park",
        "visual_description": "Woman sitting on a wooden railing outdoors with dense green trees/shrubs."
    },
    
    # 3. Home Interior
    {
        "image_id": "15924",
        "file_name": "872fc33127ea1bff445f180e91ea979f.jpg",
        "true_scene": "home interior",
        "visual_description": "Woman reclining on lounger cushions inside a home with stairs and picture frames."
    },
    {
        "image_id": "20155",
        "file_name": "0205895cfbb5348d94fda8ce32272fa5.jpg",
        "true_scene": "home interior",
        "visual_description": "Woman sitting on a white sofa indoors with patterned pillows."
    },
    {
        "image_id": "17402",
        "file_name": "8cca49fbcf6adea78b6fe875c06edf48.jpg",
        "true_scene": "home interior",
        "visual_description": "Woman walking down a carpeted wooden staircase inside a house."
    },
    
    # 4. Office Candidates (No true offices exist; we evaluate predictions on these false positives)
    {
        "image_id": "12719",
        "file_name": "e778753e5302e8047fdddb88aeed0c37.jpg",
        "true_scene": "studio background",
        "visual_description": "Woman standing with arms crossed against a completely plain white studio backdrop."
    },
    {
        "image_id": "19189",
        "file_name": "88c840fa10f5ee1ac241b8097df3574e.jpg",
        "true_scene": "press event",
        "visual_description": "Woman standing on a red carpet with a logo step-and-repeat backdrop."
    },
    {
        "image_id": "18208",
        "file_name": "c9d696c1abd41188c49b0a88ed46161e.jpg",
        "true_scene": "runway show",
        "visual_description": "Model walking down a fashion show runway with seated audience in background."
    }
]

# Prompts
OLD_PROMPTS = {
    "office": "a photo taken in an office",
    "urban street": "a photo taken on an urban street",
    "park": "a photo taken in a park",
    "home interior": "a photo taken in a home interior"
}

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
    print("Loading CLIP Model & Processor...")
    model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
    
    scenes = config.SCENE_VOCAB
    
    # 1. Precompute old single-prompt text features
    old_prompt_list = [OLD_PROMPTS[s] for s in scenes]
    inputs_old = processor(text=old_prompt_list, return_tensors="pt", padding=True)
    with torch.no_grad():
        text_outputs_old = model.get_text_features(**inputs_old)
        text_features_old = text_outputs_old.pooler_output if not isinstance(text_outputs_old, torch.Tensor) else text_outputs_old
        old_text_features = text_features_old / text_features_old.norm(dim=-1, keepdim=True)
        
    # 2. Precompute Method A ensembled text features
    ensembled_features = []
    for scene in scenes:
        prompts = IMPROVED_SCENE_PROMPTS[scene]
        inputs_ens = processor(text=prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_outputs_ens = model.get_text_features(**inputs_ens)
            text_features_ens = text_outputs_ens.pooler_output if not isinstance(text_outputs_ens, torch.Tensor) else text_outputs_ens
            norm_features = text_features_ens / text_features_ens.norm(dim=-1, keepdim=True)
            avg_feature = norm_features.mean(dim=0, keepdim=True)
            avg_feature = avg_feature / avg_feature.norm(dim=-1, keepdim=True)
            ensembled_features.append(avg_feature)
            
    ensembled_text_features = torch.cat(ensembled_features, dim=0)
    
    # 3. Classify and compare
    old_correct = 0
    new_correct = 0
    total_valid = 0
    
    print("\n" + "="*90)
    print("CURATED SCENE CLASSIFICATION TEST RESULTS")
    print("="*90)
    
    for item in CURATED_TEST_SET:
        image_id = item["image_id"]
        file_path = str(config.RAW_IMAGES_DIR / item["file_name"])
        true_scene = item["true_scene"]
        desc = item["visual_description"]
        
        if not os.path.exists(file_path):
            print(f"Error: File not found for ID {image_id} at {file_path}")
            continue
            
        img = Image.open(file_path).convert("RGB")
        inputs_img = processor(images=img, return_tensors="pt")
        
        with torch.no_grad():
            img_outputs = model.get_image_features(**inputs_img)
            img_features = img_outputs.pooler_output if not isinstance(img_outputs, torch.Tensor) else img_outputs
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
            
            # Old Classification
            logits_old = (img_features @ old_text_features.T) * 100.0
            probs_old = torch.softmax(logits_old, dim=-1).squeeze(0)
            pred_idx_old = probs_old.argmax().item()
            pred_scene_old = scenes[pred_idx_old]
            conf_old = probs_old[pred_idx_old].item()
            
            # Method A Ensembled Classification
            logits_new = (img_features @ ensembled_text_features.T) * 100.0
            probs_new = torch.softmax(logits_new, dim=-1).squeeze(0)
            pred_idx_new = probs_new.argmax().item()
            pred_scene_new = scenes[pred_idx_new]
            conf_new = probs_new[pred_idx_new].item()
            
        is_valid = true_scene in scenes
        if is_valid:
            total_valid += 1
            if pred_scene_old == true_scene:
                old_correct += 1
            if pred_scene_new == true_scene:
                new_correct += 1
                
        print(f"\nID: {image_id} | True Scene: '{true_scene}'")
        print(f"  Description: {desc}")
        print(f"  Old Pred: '{pred_scene_old}' (conf: {conf_old:.4f}) {'[CORRECT]' if pred_scene_old == true_scene else '[WRONG]'}")
        print(f"  New Pred: '{pred_scene_new}' (conf: {conf_new:.4f}) {'[CORRECT]' if pred_scene_new == true_scene else '[WRONG]'}")
        
    print("\n" + "="*90)
    print("ACCURACY SUMMARY (On 9 Ground-Truth Verified Images)")
    print("="*90)
    print(f"Old Classifier Accuracy: {old_correct}/{total_valid} ({old_correct/total_valid*100:.1f}%)")
    print(f"New Classifier Accuracy: {new_correct}/{total_valid} ({new_correct/total_valid*100:.1f}%)")
    
if __name__ == "__main__":
    main()
