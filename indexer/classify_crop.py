import torch
from PIL import Image
from typing import Dict, Any, List
import config

class CropClassifier:
    """
    Handles zero-shot classification of garment crops using CLIP.
    
    ML REASONING DESIGN:
    Instead of running two independent classification passes (one for color and one for category),
    we perform a single JOINT classification pass scoring all combinations of color and category,
    e.g., "a photo of a blue t-shirt".
    
    Why this is superior:
    1. Contextual Binding: CLIP is pre-trained on descriptive captions containing both noun and adjectives.
       Evaluating color in isolation (e.g., just "blue" vs "red") can easily confuse CLIP with background
       or irrelevant pixels. Evaluating them together allows CLIP to locate and bind the color to the
       garment context correctly.
    2. Speed: We precompute the text features for all N_colors * N_categories (12 * 9 = 108) combinations
       at initialization. In the indexing loop, we only run 1 forward pass on the crop image and do a
       fast matrix multiplication.
    3. Mathematical Rigor: We reshape the joint probabilities into a matrix and compute the marginal
       probabilities for colors (summing across categories) and categories (summing across colors) to 
       derive the final predicted labels and clean confidence scores.
    """
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self.colors = config.COLOR_VOCAB
        self.categories = config.CATEGORY_VOCAB
        
        # Generate 108 joint prompt combinations
        self.prompts = [
            f"a photo of a {color} {category}" 
            for color in self.colors 
            for category in self.categories
        ]
        
        # Precompute and normalize text embeddings for joint prompts
        inputs = self.processor(text=self.prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_outputs = self.model.get_text_features(**inputs)
            # In transformers v5, get_text_features returns a BaseModelOutputWithPooling
            # rather than a raw tensor. We extract the projected pooler_output.
            text_features = text_outputs.pooler_output if not isinstance(text_outputs, torch.Tensor) else text_outputs
            # L2 normalize the text features
            self.text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    def classify(self, crop_image: Image.Image) -> Dict[str, Any]:
        """
        Performs zero-shot classification on a single garment crop.

        Args:
            crop_image (Image.Image): Cropped PIL image of a garment.

        Returns:
            Dict[str, Any]: Classification results containing color/category predictions and confidence scores.
        """
        return self.classify_batch([crop_image])[0]

    def classify_batch(self, crop_images: List[Image.Image]) -> List[Dict[str, Any]]:
        """
        Performs zero-shot classification on a batch of garment crops.
        This optimizes CPU forward pass efficiency significantly.

        Args:
            crop_images (List[Image.Image]): List of cropped PIL images.

        Returns:
            List[Dict[str, Any]]: List of classification results.
        """
        if not crop_images:
            return []

        # Explicitly convert images to RGB to handle non-RGB (grayscale/RGBA/CMYK) modes safely
        rgb_images = [img.convert("RGB") for img in crop_images]

        inputs = self.processor(images=rgb_images, return_tensors="pt", padding=True)
        with torch.no_grad():
            image_outputs = self.model.get_image_features(**inputs)
            # In transformers v5, get_image_features returns a BaseModelOutputWithPooling
            # rather than a raw tensor. We extract the projected pooler_output.
            image_features = image_outputs.pooler_output if not isinstance(image_outputs, torch.Tensor) else image_outputs
            # L2 normalize image features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # Compute cosine similarity logits (scaled by 100)
            logits = (image_features @ self.text_features.T) * 100.0
            probs = torch.softmax(logits, dim=-1)  # Shape: (batch_size, 108)
            
            batch_results = []
            for i in range(len(crop_images)):
                single_probs = probs[i]
                
                # Reshape to (N_colors, N_categories) matrix to compute marginal distributions
                probs_matrix = single_probs.view(len(self.colors), len(self.categories))
                
                # Marginal Color Probability
                color_probs = probs_matrix.sum(dim=1)
                pred_color_idx = color_probs.argmax().item()
                pred_color = self.colors[pred_color_idx]
                color_conf = color_probs[pred_color_idx].item()
                
                # Marginal Category Probability
                category_probs = probs_matrix.sum(dim=0)
                pred_category_idx = category_probs.argmax().item()
                pred_category = self.categories[pred_category_idx]
                category_conf = category_probs[pred_category_idx].item()
                
                batch_results.append({
                    "color": pred_color,
                    "color_confidence": color_conf,
                    "category": pred_category,
                    "category_confidence": category_conf
                })
                
        return batch_results
