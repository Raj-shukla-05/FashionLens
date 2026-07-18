import unittest
import os
import json
import tempfile
import sqlite3
from pathlib import Path
from PIL import Image
import numpy as np

import config
from indexer.crop_garments import crop_garment_instances
from indexer.load_annotations import load_subsampled_annotations
from indexer.build_index import init_db, load_or_create_faiss_index

class TestIndexer(unittest.TestCase):
    def test_degenerate_box_handling(self):
        """
        Verify that crop_garment_instances safely handles and skips bboxes with near-zero dimensions.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = os.path.join(tmpdir, "test_img.jpg")
            img = Image.new("RGB", (100, 100), color="red")
            img.save(img_path)
            
            # 1. Test standard valid bbox
            valid_ann = [{"id": 1, "bbox": [10.0, 10.0, 50.0, 50.0]}]
            crops = crop_garment_instances(img_path, valid_ann, padding_pct=0.0)
            self.assertEqual(len(crops), 1)
            self.assertEqual(crops[0]["annotation_id"], 1)
            self.assertEqual(crops[0]["crop_image"].size, (50, 50))
            
            # 2. Test degenerate width/height bbox (<= 1.0)
            degenerate_ann = [{"id": 2, "bbox": [10.0, 10.0, 0.5, 0.5]}]
            crops = crop_garment_instances(img_path, degenerate_ann)
            self.assertEqual(len(crops), 0)  # Should skip
            
            # 3. Test empty/missing bbox
            invalid_ann = [{"id": 3, "bbox": []}]
            crops = crop_garment_instances(img_path, invalid_ann)
            self.assertEqual(len(crops), 0)

    def test_subsampling_determinism(self):
        """
        Verify that load_subsampled_annotations is 100% deterministic (reproducibility).
        """
        # Call it twice and check the lists of selected image IDs
        dataset_1 = load_subsampled_annotations()
        dataset_2 = load_subsampled_annotations()
        
        self.assertEqual(len(dataset_1), len(dataset_2))
        self.assertEqual(list(dataset_1.keys()), list(dataset_2.keys()))
        
        # Verify deterministic fields for a sample entry
        first_key = list(dataset_1.keys())[0]
        self.assertEqual(dataset_1[first_key]["id"], dataset_2[first_key]["id"])
        self.assertEqual(dataset_1[first_key]["file_path"], dataset_2[first_key]["file_path"])

    def test_database_initialization(self):
        """
        Verify that init_db creates the correct tables and indexes.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_attributes.db"
            init_db(db_path)
            
            self.assertTrue(db_path.exists())
            
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Check tables exist
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = {row[0] for row in cursor.fetchall()}
            self.assertIn("images", tables)
            self.assertIn("garments", tables)
            
            # Check indexes exist
            cursor.execute("SELECT name FROM sqlite_master WHERE type='index'")
            indexes = {row[0] for row in cursor.fetchall()}
            self.assertIn("idx_images_scene", indexes)
            self.assertIn("idx_garments_cat_color", indexes)
            self.assertIn("idx_garments_image_id", indexes)
            
            conn.close()

if __name__ == "__main__":
    unittest.main()
