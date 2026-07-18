import torch
from PIL import Image
from typing import Dict, Any
import config

class SceneClassifier:
    """
    Handles zero-shot scene/environment classification for full images using CLIP.
    
    Prompts are designed to evaluate the contextual location of the photo, mapping to:
    'office', 'urban street', 'park', or 'home interior'.
    """
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self.scenes = config.SCENE_VOCAB
        
        # Build natural prompts for the scene categories
        self.prompts = []
        for scene in self.scenes:
            if scene == "office":
                self.prompts.append("a photo taken in an office")
            elif scene == "urban street":
                self.prompts.append("a photo taken on an urban street")
            elif scene == "park":
                self.prompts.append("a photo taken in a park")
            elif scene == "home interior":
                self.prompts.append("a photo taken in a home interior")
            else:
                self.prompts.append(f"a photo of a {scene}")
                
        # Precompute and normalize text embeddings for scene prompts
        inputs = self.processor(text=self.prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_outputs = self.model.get_text_features(**inputs)
            # In transformers v5, get_text_features returns a BaseModelOutputWithPooling
            # rather than a raw tensor. We extract the projected pooler_output.
            text_features = text_outputs.pooler_output if not isinstance(text_outputs, torch.Tensor) else text_outputs
            # L2 normalize text features
            self.text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    def classify(self, image: Image.Image) -> Dict[str, Any]:
        """
        Performs scene classification on the whole image.

        Args:
            image (Image.Image): Full uncropped PIL image.

        Returns:
            Dict[str, Any]: Predicted scene label and confidence score.
        """
        # Explicitly convert to RGB mode
        image_rgb = image.convert("RGB")
        inputs = self.processor(images=image_rgb, return_tensors="pt")
        with torch.no_grad():
            image_outputs = self.model.get_image_features(**inputs)
            # In transformers v5, get_image_features returns a BaseModelOutputWithPooling
            # rather than a raw tensor. We extract the projected pooler_output.
            image_features = image_outputs.pooler_output if not isinstance(image_outputs, torch.Tensor) else image_outputs
            # L2 normalize image features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Compute cosine similarity logits. We scale by 100 for softmax stability
            logits = (image_features @ self.text_features.T) * 100.0
            probs = torch.softmax(logits, dim=-1).squeeze(0)  # Shape: (4,)
            
            pred_idx = probs.argmax().item()
            pred_scene = self.scenes[pred_idx]
            confidence = probs[pred_idx].item()
            
        return {
            "scene": pred_scene,
            "scene_confidence": confidence
        }
