import unittest
import logging
from transformers import CLIPModel, CLIPProcessor
import config
from retriever.query_parser import QueryParser
from retriever.search import FashionRetriever

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TestRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Initialize single CLIP instance to share across tests and save memory
        logger.info("Initializing CLIP Model for retriever tests...")
        cls.model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME).to(config.DEVICE)
        cls.processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
        cls.parser = QueryParser(model=cls.model, processor=cls.processor)

    def test_query_1_raincoat(self):
        query = "A person in a bright yellow raincoat."
        res = self.parser.parse_query(query)
        self.assertIn("yellow", res["colors"])
        self.assertIn("coat/outerwear", res["categories"])
        self.assertIsNone(res["scene"])

    def test_query_2_office(self):
        query = "Professional business attire inside a modern office."
        res = self.parser.parse_query(query)
        self.assertEqual(res["scene"], "office")

    def test_query_3_park(self):
        query = "Someone wearing a blue shirt sitting on a park bench."
        res = self.parser.parse_query(query)
        self.assertIn("blue", res["colors"])
        self.assertIn("button-down shirt", res["categories"])
        self.assertEqual(res["scene"], "park")

    def test_query_4_city(self):
        query = "Casual weekend outfit for a city walk."
        res = self.parser.parse_query(query)
        # "city" should map to "urban street" via SCENE_SYNONYMS
        self.assertEqual(res["scene"], "urban street")

    def test_query_5_formal(self):
        query = "A red tie and a white shirt in a formal setting."
        res = self.parser.parse_query(query)
        self.assertIn("red", res["colors"])
        self.assertIn("white", res["colors"])
        self.assertIn("tie", res["categories"])
        self.assertIn("button-down shirt", res["categories"])
        
        # Verify compositionality pairings
        pairs = res["garment_pairs"]
        # Convert list of lists/tuples to sets of sorted tuples for comparison
        pair_set = {tuple(sorted([c or "None", cat or "None"])) for c, cat in pairs}
        # Expected pairs: red tie -> ("red", "tie"), white shirt -> ("white", "button-down shirt")
        self.assertTrue(
            any("red" in p and "tie" in p for p in pair_set),
            f"Expected red tie pair in garment pairs: {pairs}"
        )
        self.assertTrue(
            any("white" in p and "button-down shirt" in p for p in pair_set),
            f"Expected white shirt pair in garment pairs: {pairs}"
        )

    def test_empty_result_fallback(self):
        # We need the full retriever (which requires index files to be present on disk)
        try:
            retriever = FashionRetriever(model=self.model, processor=self.processor)
        except FileNotFoundError:
            self.skipTest("Index files do not exist yet. Run indexer first.")
            
        # A query with valid terms but a combination that doesn't exist in the database
        non_existent_query = "a purple t-shirt and an orange blazer"
        
        # Verify parsed query has the correct structured slots
        parsed = retriever.parser.parse_query(non_existent_query)
        self.assertIn("purple", parsed["colors"])
        self.assertIn("t-shirt", parsed["categories"])
        self.assertIn("orange", parsed["colors"])
        self.assertIn("blazer", parsed["categories"])
        
        # Run search
        results = retriever.search(non_existent_query, top_k=5)
        
        # Should not return empty results, but fallback to dense ranking
        self.assertGreater(len(results), 0)
        # All returned items should have is_fallback set to True
        for r in results:
            self.assertTrue(r["is_fallback"])
            self.assertGreater(r["score"], 0)
            
if __name__ == "__main__":
    unittest.main()
