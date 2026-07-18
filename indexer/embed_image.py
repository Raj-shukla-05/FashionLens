import torch
from PIL import Image
from typing import List
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class ImageEmbedder:
    """
    Computes global CLIP image embeddings for full (uncropped) images,
    pre-normalizes them (L2), and returns them as numpy arrays (suitable for FAISS).
    """
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor

    def embed(self, image: Image.Image) -> np.ndarray:
        """
        Computes and L2-normalizes the global CLIP embedding for a single PIL Image.

        Args:
            image (Image.Image): The input image.

        Returns:
            np.ndarray: A 1D float32 numpy array of shape (embedding_dim,) representing the normalized embedding.
        """
        # Convert to RGB mode for robustness
        image_rgb = image.convert("RGB")
        inputs = self.processor(images=image_rgb, return_tensors="pt")
        with torch.no_grad():
            image_outputs = self.model.get_image_features(**inputs)
            # In transformers v5, get_image_features returns a BaseModelOutputWithPooling
            # rather than a raw tensor. We extract the projected pooler_output.
            image_features = image_outputs.pooler_output if not isinstance(image_outputs, torch.Tensor) else image_outputs
            # L2 normalization
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            # Convert to numpy float32 and squeeze to 1D
            embedding = image_features.cpu().numpy().squeeze(0).astype(np.float32)
        return embedding

    def embed_batch(self, images: List[Image.Image]) -> np.ndarray:
        """
        Computes and L2-normalizes the global CLIP embeddings for a batch of PIL Images.

        Args:
            images (List[Image.Image]): A list of PIL Images.

        Returns:
            np.ndarray: A 2D float32 numpy array of shape (batch_size, embedding_dim) representing the normalized embeddings.
        """
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        
        # Convert all to RGB
        rgb_images = [img.convert("RGB") for img in images]
        inputs = self.processor(images=rgb_images, return_tensors="pt", padding=True)
        with torch.no_grad():
            image_outputs = self.model.get_image_features(**inputs)
            image_features = image_outputs.pooler_output if not isinstance(image_outputs, torch.Tensor) else image_outputs
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            embeddings = image_features.cpu().numpy().astype(np.float32)
        return embeddings

if __name__ == "__main__":
    # Minimal script entry point for verify testing
    from transformers import CLIPModel, CLIPProcessor
    import config
    
    logger.info("Initializing CLIP Model & Processor for verification...")
    model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME).to(config.DEVICE)
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
    
    embedder = ImageEmbedder(model, processor)
    
    # Create a dummy image
    dummy_img = Image.new("RGB", (224, 224), color="blue")
    embedding = embedder.embed(dummy_img)
    
    logger.info(f"Verification successful!")
    logger.info(f"Embedding shape: {embedding.shape}")
    logger.info(f"Embedding dtype: {embedding.dtype}")
    # Verify L2 normalized: norm should be close to 1.0
    norm = np.linalg.norm(embedding)
    logger.info(f"Embedding L2 norm: {norm:.6f}")
    assert np.isclose(norm, 1.0, atol=1e-5), "Embedding is not properly L2 normalized!"
