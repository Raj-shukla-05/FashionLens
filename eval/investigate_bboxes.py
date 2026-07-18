import json
import sqlite3
from pathlib import Path

# Path Configuration
SQLITE_DB_PATH = Path("data/processed/attributes.db")
ANNOTATIONS_FILE = Path("data/raw/annotations/instances_attributes_val2020.json")

def calculate_iou(box1, box2):
    """
    Calculates the Intersection-over-Union (IoU) of two bounding boxes in [x, y, w, h] format.
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    b1_x1, b1_y1, b1_x2, b1_y2 = x1, y1, x1 + w1, y1 + h1
    b2_x1, b2_y1, b2_x2, b2_y2 = x2, y2, x2 + w2, y2 + h2
    
    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)
    
    if inter_x2 < inter_x1 or inter_y2 < inter_y1:
        return 0.0
        
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area
    
    if union_area <= 0:
        return 0.0
        
    return inter_area / union_area

def main():
    # 1. Connect to SQLite and fetch garment records for images 2083 and 17833
    conn = sqlite3.connect(SQLITE_DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    garments = {}
    for image_id in ["2083", "17833"]:
        cursor.execute(
            "SELECT * FROM garments WHERE image_id = ?", (image_id,)
        )
        garments[image_id] = [dict(row) for row in cursor.fetchall()]
    conn.close()
    
    # 2. Load raw Fashionpedia annotations and categories
    with open(ANNOTATIONS_FILE, "r") as f:
        data = json.load(f)
        
    categories = {cat["id"]: cat["name"] for cat in data["categories"]}
    
    # Find all annotations for the two target images
    raw_annotations = { "2083": [], "17833": [] }
    for ann in data["annotations"]:
        image_id_str = str(ann["image_id"])
        if image_id_str in raw_annotations:
            raw_annotations[image_id_str].append({
                "id": ann["id"],
                "bbox": ann["bbox"],  # [x, y, w, h]
                "category_id": ann["category_id"],
                "category_name": categories.get(ann["category_id"], "unknown")
            })
            
    # 3. Analyze each image
    for img_id in ["2083", "17833"]:
        print(f"\n========================================================")
        print(f"IMAGE ID: {img_id}")
        print(f"========================================================")
        
        print("\n--- SQLite Garment Database Records ---")
        img_garments = garments[img_id]
        for g in img_garments:
            bbox_formatted = [round(v, 2) for v in json.loads(g["bbox"])]
            print(f"Garment ID: {g['garment_id']}")
            print(f"  Annotation ID Ref: {g['annotation_id']}")
            print(f"  Classified Category: '{g['category']}' (conf: {g['category_confidence']:.4f})")
            print(f"  Classified Color: '{g['color']}' (conf: {g['color_confidence']:.4f})")
            print(f"  Bbox [x, y, w, h]: {bbox_formatted}")
            
        print("\n--- Raw Fashionpedia Annotations ---")
        img_anns = raw_annotations[img_id]
        for ann in img_anns:
            bbox_formatted = [round(v, 2) for v in ann["bbox"]]
            print(f"Ann ID: {ann['id']}")
            print(f"  Original Category: '{ann['category_name']}' (ID: {ann['category_id']})")
            print(f"  Bbox [x, y, w, h]: {bbox_formatted}")
            
        print("\n--- High IoU Pairwise Overlaps (IoU >= 0.1) ---")
        found_overlap = False
        for i in range(len(img_anns)):
            for j in range(i + 1, len(img_anns)):
                ann1 = img_anns[i]
                ann2 = img_anns[j]
                iou = calculate_iou(ann1["bbox"], ann2["bbox"])
                if iou >= 0.1:
                    found_overlap = True
                    print(f"Ann {ann1['id']} ('{ann1['category_name']}') <-> Ann {ann2['id']} ('{ann2['category_name']}')")
                    print(f"  IoU: {iou:.4f}")
                    # Print containment percentages
                    box1_area = ann1["bbox"][2] * ann1["bbox"][3]
                    box2_area = ann2["bbox"][2] * ann2["bbox"][3]
                    # Calculate intersection area
                    x1, y1, w1, h1 = ann1["bbox"]
                    x2, y2, w2, h2 = ann2["bbox"]
                    b1_x1, b1_y1, b1_x2, b1_y2 = x1, y1, x1 + w1, y1 + h1
                    b2_x1, b2_y1, b2_x2, b2_y2 = x2, y2, x2 + w2, y2 + h2
                    inter_w = max(0, min(b1_x2, b2_x2) - max(b1_x1, b2_x1))
                    inter_h = max(0, min(b1_y2, b2_y2) - max(b1_y1, b2_y1))
                    inter_area = inter_w * inter_h
                    
                    pct1 = (inter_area / box1_area) * 100
                    pct2 = (inter_area / box2_area) * 100
                    print(f"  Intersection area: {inter_area:.2f}")
                    print(f"  % of Ann {ann1['id']} contained: {pct1:.1f}%")
                    print(f"  % of Ann {ann2['id']} contained: {pct2:.1f}%")
                    
        if not found_overlap:
            print("No high IoU overlaps found.")

if __name__ == "__main__":
    main()
