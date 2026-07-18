import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
from PIL import Image
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def crop_garment_instances(
    image_path: str, 
    annotations: List[Dict[str, Any]], 
    padding_pct: float = config.CROP_PADDING
) -> List[Dict[str, Any]]:
    """
    Loads an image from image_path, iterates over its garment annotations, applies padding
    around the bounding box, filters out degenerate/invalid boxes, and returns cropped PIL images.

    Args:
        image_path (str): Absolute file path to the image.
        annotations (List[Dict[str, Any]]): List of garment annotation dicts, each containing:
            - 'id': int (annotation_id)
            - 'bbox': List[float] [x_min, y_min, width, height]
        padding_pct (float): Padding percentage as a fraction of bbox dimensions.

    Returns:
        List[Dict[str, Any]]: List of crop records, each containing:
            - 'annotation_id': int
            - 'crop_image': PIL.Image.Image
            - 'bbox': List[float] (original bounding box)
    """
    crop_records = []
    
    # Edge case: No garments annotated/detected in the image.
    # We skip garment-level records for this image and rely on the global embedding at retrieval time.
    if not annotations:
        logger.debug(f"No garment annotations provided for {image_path}. Skipping garment crops.")
        return crop_records

    # Edge case: Corrupted / unreadable image files.
    # Wrap image loading in try/except, log and return empty, let the indexing run continue.
    try:
        if not Path(image_path).exists():
            logger.warning(f"Image path does not exist: {image_path}")
            return crop_records
        img = Image.open(image_path)
        img.load()  # Force load image data to catch truncation or corruption errors early
    except Exception as e:
        logger.error(f"Failed to load image at {image_path} due to error: {e}. Skipping image crop pass.")
        return crop_records

    img_w, img_h = img.size

    for ann in annotations:
        ann_id = ann.get("id")
        bbox = ann.get("bbox")
        
        if not bbox or len(bbox) != 4:
            logger.warning(f"Invalid bbox structure for annotation {ann_id} in {image_path}: {bbox}")
            continue

        x_min, y_min, width, height = bbox

        # Edge case: Degenerate boxes (near-zero width/height)
        # Skip and log, do not crash.
        if width <= 1.0 or height <= 1.0:
            logger.warning(
                f"Skipping degenerate bbox for annotation {ann_id} in {image_path} (width={width:.1f}, height={height:.1f})"
            )
            continue

        # Calculate padding based on config.CROP_PADDING (e.g., 8%)
        pad_x = width * padding_pct
        pad_y = height * padding_pct

        # Apply padding and constrain to image dimensions
        padded_x_min = max(0.0, x_min - pad_x)
        padded_y_min = max(0.0, y_min - pad_y)
        padded_x_max = min(float(img_w), x_min + width + pad_x)
        padded_y_max = min(float(img_h), y_min + height + pad_y)

        # Ensure valid crop coordinates
        if (padded_x_max - padded_x_min) <= 1.0 or (padded_y_max - padded_y_min) <= 1.0:
            logger.warning(f"Skipping crop with tiny padded coordinates for annotation {ann_id} in {image_path}")
            continue

        try:
            # PIL crop takes a tuple of (left, upper, right, lower)
            crop_box = (int(padded_x_min), int(padded_y_min), int(padded_x_max), int(padded_y_max))
            crop_img = img.crop(crop_box)
            # Ensure crop is not empty and has valid dimensions
            if crop_img.width > 0 and crop_img.height > 0:
                crop_records.append({
                    "annotation_id": ann_id,
                    "crop_image": crop_img,
                    "bbox": bbox
                })
        except Exception as e:
            logger.error(f"Error cropping annotation {ann_id} in {image_path}: {e}")
            continue

    return crop_records

if __name__ == "__main__":
    # Script entry point for testing/verifying Step 3
    from indexer.load_annotations import load_subsampled_annotations
    
    logger.info("Running Step 3 test verification...")
    subsampled = load_subsampled_annotations()
    
    # Pick the first image that actually has annotations
    test_img_data = None
    for img_id, data in subsampled.items():
        if data["annotations"]:
            test_img_data = data
            break
            
    if test_img_data:
        logger.info(f"Testing crops on image ID {test_img_data['id']} (path: {test_img_data['file_path']})")
        logger.info(f"Original image size: {test_img_data['width']}x{test_img_data['height']}")
        logger.info(f"Number of annotations to crop: {len(test_img_data['annotations'])}")
        
        crops = crop_garment_instances(test_img_data["file_path"], test_img_data["annotations"])
        logger.info(f"Successfully generated {len(crops)} crops.")
        for i, crop in enumerate(crops):
            logger.info(
                f"Crop {i+1} (ann_id: {crop['annotation_id']}): original bbox {crop['bbox']} -> size {crop['crop_image'].size}"
            )
    else:
        logger.warning("No test image with annotations found in subsampled set.")
