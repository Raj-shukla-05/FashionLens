import json
import random
import logging
from pathlib import Path
from typing import Dict, List, Any
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_subsampled_annotations() -> Dict[str, Any]:
    """
    Parses the Fashionpedia annotation JSON, subsamples the images deterministically to config.N_IMAGES_TARGET
    using config.RANDOM_SEED while preferring category diversity, and extracts bounding boxes/segmentation
    geometry per garment instance (discarding category/attribute labels).

    Returns:
        Dict[str, Any]: A dictionary mapping image_id (str) to image metadata:
            - 'id': int
            - 'file_name': str
            - 'file_path': str
            - 'width': int
            - 'height': int
            - 'annotations': List of Dicts, each with:
                - 'id': int
                - 'bbox': List[float] [x_min, y_min, width, height]
                - 'segmentation': List[List[float]]
    """
    # 1. Load the annotation JSON
    annotations_file = Path(config.ANNOTATIONS_FILE)
    if not annotations_file.exists():
        raise FileNotFoundError(f"Annotations file not found at {annotations_file}")

    logger.info(f"Loading annotations from {annotations_file}...")
    with open(annotations_file, "r") as f:
        data = json.load(f)

    logger.info(f"Loaded {len(data['images'])} images and {len(data['annotations'])} annotations.")

    # Filter image candidates by physical existence in the raw images directory
    valid_image_ids = set()
    for img in data["images"]:
        file_path = Path(config.RAW_IMAGES_DIR) / img["file_name"]
        if file_path.exists():
            valid_image_ids.add(img["id"])
        else:
            logger.warning(f"Image file {img['file_name']} not found in images directory, skipping.")

    # Map category ID to category name to filter out accessories and sub-region parts
    cat_id_to_name = {cat["id"]: cat["name"] for cat in data["categories"]}
    
    # Keep only main garments and tie, discarding non-garment accessories (shoe, bag, belt, glasses, etc.)
    # and sub-region parts/closures/decorations (collar, pocket, zipper, bead, etc.)
    allowed_categories = {
        "shirt, blouse",
        "top, t-shirt, sweatshirt",
        "sweater",
        "cardigan",
        "jacket",
        "vest",
        "pants",
        "shorts",
        "skirt",
        "coat",
        "dress",
        "jumpsuit",
        "cape",
        "tie"
    }

    # Map image_id to its annotations (geometry only)
    image_to_annotations = {}
    filtered_count = 0
    for ann in data["annotations"]:
        image_id = ann["image_id"]
        # Only process annotations for images that physically exist
        if image_id not in valid_image_ids:
            continue
            
        cat_name = cat_id_to_name.get(ann.get("category_id"))
        if cat_name not in allowed_categories:
            filtered_count += 1
            continue
            
        if image_id not in image_to_annotations:
            image_to_annotations[image_id] = []
        
        # DESIGN DECISION (Section 3): Fashionpedia's category/attribute labels are explicitly
        # discarded here. We ONLY retain geometry (bbox and segmentation) to ensure our zero-shot
        # pipeline is truly generalizable and re-derived independently via CLIP on garment crops.
        clean_ann = {
            "id": ann["id"],
            "bbox": ann["bbox"],  # [x_min, y_min, width, height]
            "segmentation": ann.get("segmentation", [])
        }
        image_to_annotations[image_id].append(clean_ann)

    logger.info(f"Filtered out {filtered_count} non-garment accessory and part-level annotations across the dataset.")

    # 2. Subsample deterministically while maintaining category diversity
    category_to_images = {}
    for ann in data["annotations"]:
        cat_id = ann["category_id"]
        image_id = ann["image_id"]
        if image_id not in valid_image_ids:
            continue
            
        if cat_id not in category_to_images:
            category_to_images[cat_id] = []
        if image_id not in category_to_images[cat_id]:
            category_to_images[cat_id].append(image_id)

    # Sort categories and image lists to make shuffling 100% deterministic regardless of dictionary ordering
    sorted_cat_ids = sorted(list(category_to_images.keys()))
    for cat_id in sorted_cat_ids:
        category_to_images[cat_id].sort()

    # Create a deterministic random generator with our seed
    rng = random.Random(config.RANDOM_SEED)

    # Shuffle the image lists per category using the seeded generator
    for cat_id in sorted_cat_ids:
        rng.shuffle(category_to_images[cat_id])

    selected_image_ids = set()
    target_count = config.N_IMAGES_TARGET

    # Round-robin selection: take one image from each category list until we reach target_count
    # This guarantees maximum category diversity.
    pointers = {cat_id: 0 for cat_id in sorted_cat_ids}
    active_categories = list(sorted_cat_ids)

    while len(selected_image_ids) < target_count and active_categories:
        next_active_categories = []
        for cat_id in active_categories:
            idx = pointers[cat_id]
            img_list = category_to_images[cat_id]
            
            selected_in_cat = False
            while idx < len(img_list):
                img_id = img_list[idx]
                pointers[cat_id] += 1
                idx += 1
                if img_id not in selected_image_ids:
                    selected_image_ids.add(img_id)
                    selected_in_cat = True
                    break
            
            # If we still have more images in this category, keep it active for next round
            if pointers[cat_id] < len(img_list):
                next_active_categories.append(cat_id)
            
            if len(selected_image_ids) == target_count:
                break
        active_categories = next_active_categories

    # If we still need more images to hit the target count, fill in from remaining valid images
    all_image_ids_sorted = sorted(list(valid_image_ids))
    rng.shuffle(all_image_ids_sorted)
    for img_id in all_image_ids_sorted:
        if len(selected_image_ids) >= target_count:
            break
        if img_id not in selected_image_ids:
            selected_image_ids.add(img_id)

    logger.info(f"Selected {len(selected_image_ids)} images out of {len(valid_image_ids)} available valid images.")

    # 3. Create the final dict of metadata for the selected images
    id_to_image_metadata = {img["id"]: img for img in data["images"]}
    
    subsampled_dataset = {}
    
    # Sort selected image IDs to make the final dataset output order deterministic
    for img_id in sorted(list(selected_image_ids)):
        img_meta = id_to_image_metadata[img_id]
        file_name = img_meta["file_name"]
        file_path = str(Path(config.RAW_IMAGES_DIR) / file_name)
        
        subsampled_dataset[str(img_id)] = {
            "id": img_id,
            "file_name": file_name,
            "file_path": file_path,
            "width": img_meta["width"],
            "height": img_meta["height"],
            "annotations": image_to_annotations.get(img_id, [])
        }

    return subsampled_dataset

if __name__ == "__main__":
    # Script entry point for manual inspection/testing
    dataset = load_subsampled_annotations()
    print(f"Subsampled dataset size: {len(dataset)}")
    first_key = list(dataset.keys())[0]
    print(f"Sample image key: {first_key}")
    # Print the sample entry nicely formatted
    print("Sample data entry:")
    sample_data = dataset[first_key].copy()
    # truncate annotations display if too long
    if len(sample_data["annotations"]) > 2:
        sample_data["annotations"] = sample_data["annotations"][:2] + [{"truncated": True}]
    print(json.dumps(sample_data, indent=2))
