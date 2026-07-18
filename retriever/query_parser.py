import re
import logging
import torch
import numpy as np
from typing import Dict, Any, List, Optional
from transformers import CLIPModel, CLIPProcessor

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

STOP_WORDS = {
    "a", "an", "the", "in", "on", "at", "with", "wearing", "someone", 
    "person", "people", "sitting", "standing", "by", "for", "of", "and", 
    "or", "is", "are", "some", "showing", "photo", "picture", "image",
    "wears", "dressed", "clothes", "clothing", "garment", "garments", 
    "look", "looks", "outfit", "outfits", "style", "fashion", "bright",
    "dark", "light", "colorful", "someone's", "inside", "modern", "casual", 
    "weekend", "walk", "formal", "setting", "business", "attire", "professional",
    "bench"
}

class QueryParser:
    """
    Parses natural language queries into structured slots (colors, categories, scene)
    using rule-based matching with synonym mapping, and a CLIP-embedding-based soft
    fallback for open-vocabulary/unmatched terms.
    """
    def __init__(self, model: Optional[CLIPModel] = None, processor: Optional[CLIPProcessor] = None):
        self.device = config.DEVICE
        
        # Load model and processor if not provided
        if model is not None and processor is not None:
            self.model = model
            self.processor = processor
        else:
            logger.info("Initializing CLIP Model & Processor for Query Parser...")
            self.model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
            
        self.colors = config.COLOR_VOCAB
        self.categories = config.CATEGORY_VOCAB
        self.scenes = config.SCENE_VOCAB
        
        self.color_synonyms = config.COLOR_SYNONYMS
        self.category_synonyms = config.CATEGORY_SYNONYMS
        self.scene_synonyms = config.SCENE_SYNONYMS
        
        # Precompute L2-normalized embeddings for canonical vocabularies to speed up soft fallback
        self._precompute_vocab_embeddings()

    def _precompute_vocab_embeddings(self):
        """
        Precomputes L2-normalized template embeddings for all canonical vocab terms.
        """
        self.vocab_templates = []
        self.vocab_map = []
        
        for term in self.colors:
            self.vocab_templates.append(f"the color {term}")
            self.vocab_map.append(("color", term))
        for term in self.categories:
            self.vocab_templates.append(f"a photo of a {term}")
            self.vocab_map.append(("category", term))
        for term in self.scenes:
            self.vocab_templates.append(f"a photo taken in a {term}")
            self.vocab_map.append(("scene", term))
            
        # Compute embeddings for template strings to improve CLIP concept matching
        inputs = self.processor(text=self.vocab_templates, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_outputs = self.model.get_text_features(**inputs)
            text_features = text_outputs.pooler_output if not isinstance(text_outputs, torch.Tensor) else text_outputs
            # L2 normalize
            self.vocab_features = (text_features / text_features.norm(dim=-1, keepdim=True)).to(self.device)

    def parse_query(self, query: str, similarity_threshold: float = 0.82) -> Dict[str, Any]:
        """
        Parses a natural language query into structured colors, categories, and scene.
        
        Args:
            query (str): The natural language query.
            similarity_threshold (float): Similarity threshold for soft-fallback mapping.
            
        Returns:
            Dict[str, Any]: Structured representation of the query:
                - 'colors': List[str]
                - 'categories': List[str]
                - 'scene': Optional[str]
                - 'raw_query': str
        """
        # Lowercase and clean query
        cleaned_query = query.lower().strip()
        
        # Initialize slots
        scene = None
        detected_colors = []      # list of (canonical_color, start_pos)
        detected_categories = []  # list of (canonical_category, start_pos)
        
        # Track which substrings of the query matched via exact/synonym rules
        # to avoid running soft fallback on them.
        matched_spans = []
        
        # 1. Helper to find exact/synonym matches with word boundary check
        def match_and_extract(vocab_list: List[str], syn_dict: Dict[str, str], vocab_type: str):
            nonlocal scene
            # Check all vocab and synonym entries
            all_entries = [(term, term) for term in vocab_list] + [(syn, canonical) for syn, canonical in syn_dict.items()]
            
            # Sort entries by length descending so that longer matches (e.g. "suit jacket") 
            # are matched before shorter matches (e.g. "jacket")
            all_entries.sort(key=lambda x: len(x[0]), reverse=True)
            
            for entry, canonical in all_entries:
                # Use regex with word boundaries to avoid partial word matches
                pattern = r"\b" + re.escape(entry) + r"\b"
                for match in re.finditer(pattern, cleaned_query):
                    start, end = match.span()
                    # Verify this span doesn't overlap with already matched spans
                    if not any(max(start, s_start) < min(end, s_end) for s_start, s_end in matched_spans):
                        matched_spans.append((start, end))
                        if vocab_type == "color":
                            detected_colors.append((canonical, start))
                        elif vocab_type == "category":
                            detected_categories.append((canonical, start))
                        elif vocab_type == "scene":
                            scene = canonical
                            
        # Run matchers
        match_and_extract(self.scenes, self.scene_synonyms, "scene")
        match_and_extract(self.categories, self.category_synonyms, "category")
        match_and_extract(self.colors, self.color_synonyms, "color")
        
        # 2. Extract unmatched words for soft fallback
        # First, remove matched spans from the query
        unmatched_parts = []
        last_idx = 0
        # Sort matched spans by start index
        sorted_spans = sorted(matched_spans, key=lambda x: x[0])
        for start, end in sorted_spans:
            unmatched_parts.append(cleaned_query[last_idx:start])
            last_idx = end
        unmatched_parts.append(cleaned_query[last_idx:])
        
        # Reconstruct unmatched string and split into words
        unmatched_text = " ".join(unmatched_parts)
        # Remove non-alphabetic characters
        unmatched_text = re.sub(r"[^a-zA-Z\s]", " ", unmatched_text)
        words = unmatched_text.split()
        
        # Filter out stopwords and extremely short words
        unmatched_words = [w for w in words if w not in STOP_WORDS and len(w) > 2]
        
        # 3. Apply soft-fallback using CLIP text similarity
        for word in unmatched_words:
            # Wrap in a generic noun template to align with CLIP template space
            inputs = self.processor(text=[f"a {word}"], return_tensors="pt")
            with torch.no_grad():
                word_outputs = self.model.get_text_features(**inputs)
                word_features = word_outputs.pooler_output if not isinstance(word_outputs, torch.Tensor) else word_outputs
                word_features = (word_features / word_features.norm(dim=-1, keepdim=True)).to(self.device)
                
                # Compute similarities to all vocab templates
                similarities = (word_features @ self.vocab_features.T).cpu().numpy().squeeze(0)
                
            max_idx = np.argmax(similarities)
            max_sim = similarities[max_idx]
            
            if max_sim >= similarity_threshold:
                vocab_type, canonical_val = self.vocab_map[max_idx]
                start_pos = cleaned_query.find(word)
                logger.info(
                    f"Soft-fallback: mapped unmatched term '{word}' to canonical '{canonical_val}' "
                    f"({vocab_type}) with similarity {max_sim:.4f}"
                )
                if vocab_type == "color":
                    detected_colors.append((canonical_val, start_pos))
                elif vocab_type == "category":
                    detected_categories.append((canonical_val, start_pos))
                elif vocab_type == "scene" and scene is None:
                    scene = canonical_val
                    
        # 4. Pair colors and categories based on proximity (bipartite matching)
        garment_pairs = []
        
        color_candidates = list(detected_colors)
        cat_candidates = list(detected_categories)
        
        # Calculate all pairwise distances
        pairs_with_dist = []
        for c_idx, (color, c_pos) in enumerate(color_candidates):
            for cat_idx, (cat, cat_pos) in enumerate(cat_candidates):
                dist = abs(c_pos - cat_pos)
                pairs_with_dist.append((dist, c_idx, cat_idx))
                
        # Sort by distance
        pairs_with_dist.sort(key=lambda x: x[0])
        
        paired_colors = set()
        paired_cats = set()
        
        for dist, c_idx, cat_idx in pairs_with_dist:
            if c_idx not in paired_colors and cat_idx not in paired_cats:
                color = color_candidates[c_idx][0]
                cat = cat_candidates[cat_idx][0]
                garment_pairs.append((color, cat))
                paired_colors.add(c_idx)
                paired_cats.add(cat_idx)
                
        # Add unpaired colors and categories
        for c_idx, (color, _) in enumerate(color_candidates):
            if c_idx not in paired_colors:
                garment_pairs.append((color, None))
        for cat_idx, (cat, _) in enumerate(cat_candidates):
            if cat_idx not in paired_cats:
                garment_pairs.append((None, cat))
                
        # Extract plain lists for backwards compatibility and easy debugging
        colors_list = sorted(list({color for color, _ in detected_colors}))
        categories_list = sorted(list({cat for cat, _ in detected_categories}))
                
        return {
            "colors": colors_list,
            "categories": categories_list,
            "scene": scene,
            "garment_pairs": garment_pairs,
            "raw_query": query
        }

if __name__ == "__main__":
    # Test query parser directly
    parser = QueryParser()
    
    test_queries = [
        "A person in a bright yellow raincoat.",
        "Professional business attire inside a modern office.",
        "Someone wearing a blue shirt sitting on a park bench.",
        "Casual weekend outfit for a city walk.",
        "A red tie and a white shirt in a formal setting.",
        "someone wearing a crimson windbreaker",  # crimson -> red (syn), windbreaker -> coat/outerwear (soft fallback)
        "a navy suit jacket"                      # navy -> blue (syn), suit jacket -> blazer (syn)
    ]
    
    for q in test_queries:
        res = parser.parse_query(q)
        print(f"\nQuery: '{q}'")
        print(f"Parsed: colors={res['colors']}, categories={res['categories']}, scene={res['scene']}")
