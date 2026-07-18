import os
import sqlite3
import json
from pathlib import Path

SQLITE_DB_PATH = Path("data/processed/attributes.db")

def main():
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cursor = conn.cursor()
    
    scenes = ["office", "urban street", "park", "home interior"]
    curated_candidates = {}
    
    # We sample 4 images per scene with high confidence to ensure they are clean representatives
    for scene in scenes:
        cursor.execute(
            "SELECT image_id, file_path, scene_confidence FROM images WHERE scene = ? ORDER BY scene_confidence DESC LIMIT 6",
            (scene,)
        )
        curated_candidates[scene] = cursor.fetchall()
        
    conn.close()
    
    # Generate HTML file for visual verification
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Scene Classification - Candidate Verification</title>
    <style>
        body { font-family: sans-serif; background-color: #121212; color: #fff; padding: 20px; }
        h1 { text-align: center; }
        .scene-section { margin-bottom: 40px; border-bottom: 1px solid #333; padding-bottom: 20px; }
        .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; }
        .card { background-color: #1e1e1e; padding: 10px; border-radius: 8px; border: 1px solid #444; }
        .card img { width: 100%; height: auto; aspect-ratio: 3/4; object-fit: cover; border-radius: 4px; }
        .info { margin-top: 10px; font-size: 0.9rem; }
    </style>
</head>
<body>
    <h1>Scene Classification - Candidate Verification</h1>
    <p style="text-align: center;">Verify these candidate images to build the ground-truth curated test set.</p>
"""

    for scene, items in curated_candidates.items():
        html_content += f"""
    <div class="scene-section">
        <h2>Target Scene: {scene}</h2>
        <div class="grid">
"""
        for image_id, file_path, conf in items:
            img_url = f"file:///{file_path.replace(os.sep, '/')}"
            img_name = os.path.basename(file_path)
            html_content += f"""
            <div class="card">
                <img src="{img_url}" alt="Image {image_id}">
                <div class="info">
                    <strong>ID:</strong> {image_id}<br>
                    <strong>File:</strong> {img_name}<br>
                    <strong>Conf:</strong> {conf:.4f}
                </div>
            </div>
"""
        html_content += """
        </div>
    </div>
"""

    html_content += """
</body>
</html>
"""
    
    output_path = Path("eval/curated_candidates.html")
    os.makedirs(output_path.parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
        
    print(f"Candidate HTML dashboard saved to {output_path}")
    print("\nCandidates Selected from Database:")
    for scene, items in curated_candidates.items():
        print(f"\nScene: {scene}")
        for idx, (image_id, file_path, conf) in enumerate(items):
            print(f"  {idx+1}. ID: {image_id} | Path: {file_path} | Conf: {conf:.4f}")

if __name__ == "__main__":
    main()
