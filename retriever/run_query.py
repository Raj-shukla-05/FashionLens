import argparse
import logging
import json
from retriever.search import FashionRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Query Fashion & Context Retrieval Hybrid Search Engine")
    parser.add_argument("--query", type=str, required=True, help="Natural language query string")
    parser.add_argument("--top_k", type=int, default=10, help="Number of results to return")
    args = parser.parse_args()
    
    logger.info(f"Running search for query: '{args.query}' (top_k={args.top_k})...")
    
    try:
        retriever = FashionRetriever()
        results = retriever.search(args.query, top_k=args.top_k)
    except Exception as e:
        logger.error(f"Search failed with error: {e}")
        return
        
    print(f"\n==================== SEARCH RESULTS FOR: '{args.query}' ====================")
    if not results:
        print("No results found.")
    else:
        for idx, r in enumerate(results):
            fallback_indicator = " [FALLBACK]" if r.get("is_fallback") else ""
            print(f"Rank {idx+1}: Image ID {r['image_id']} (Score: {r['score']:.4f}){fallback_indicator}")
            print(f"  Path: {r['file_path']}")
            print(f"  Scene: {r['scene']} (conf: {r['scene_confidence']:.2f})")
            print(f"  Garments:")
            if not r["garments"]:
                print("    None detected.")
            else:
                for g in r["garments"]:
                    print(f"    - {g['color']} {g['category']} (conf color: {g['color_confidence']:.2f}, cat: {g['category_confidence']:.2f})")
            print("-" * 76)
            
if __name__ == "__main__":
    main()
