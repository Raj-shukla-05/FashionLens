import logging
from indexer.build_index import build_fashion_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    logger.info("Starting Fashion & Context Retrieval Indexer CLI...")
    build_fashion_index()
    logger.info("Fashion & Context Retrieval Indexer CLI finished.")

if __name__ == "__main__":
    main()
