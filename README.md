# Fashion & Context Retrieval System

A multimodal fashion and context retrieval system that allows users to search a corpus of fashion images using natural language queries (e.g., *"A person in a bright yellow raincoat"* or *"A red tie and a white shirt in a formal setting"*). The system overcomes the compositionality and attribute-binding limitations of standard vision-language models by combining global dense embeddings with zero-shot structured garment attribute extraction (crops, categories, and colors) and scene context classification. The retriever executes hybrid queries and returns the top-k matching images with structured explanations.

---

## 1. Setup Instructions

### Prerequisites
* **Python version**: Python 3.11 is required.
* **Hardware**: CPU-only build. The system is fully optimized for CPU execution and was tested on a modest Intel Core i5-8265U @ 1.60GHz (4 physical cores / 8 threads, integrated graphics) with no GPU acceleration required.

### Installation
1. Clone or copy the repository to your local workspace directory.
2. Install the pinned dependencies from `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

### Dataset Setup
The system uses the Fashionpedia validation dataset. You must download the files manually and place them in the correct directories:

1. **Images**: Download the validation image subset (`val_test2020.zip`) from the official S3 bucket:
   * **URL**: [https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip](https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip)
   * Extract the ZIP contents so the `.jpg` files reside directly in:
     `data/raw/images/`
2. **Annotations**: Download the raw annotation JSON file:
   * **URL**: [https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json](https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json)
   * Save the file as:
     `data/raw/annotations/instances_attributes_val2020.json`

---

## 2. How to Run

All entrypoints should be run from the project root directory.

### A. Run the Indexer
Processes the raw images (defaulting to a 500-image subsample), performs zero-shot classification on full images and garment crops, generates global CLIP dense embeddings, and builds the database/index.
```bash
python -m indexer.run_indexer
```
* **Performance**: Indexing the 500-image subset takes approximately 5–7 minutes on an Intel i5 CPU.
* **Checkpointing**: The indexer checkpoints progress to disk every 20 images (`config.CHECKPOINT_INTERVAL`) to prevent progress loss in the event of an interruption.

### B. Run a Query
Query the hybrid search engine with a natural language search string:
```bash
python -m retriever.run_query --query "A red tie and a white shirt in a formal setting" --top_k 5
```

### C. Run the Evaluation Suite
Runs the 5 benchmark queries defined in the assignment and generates a rich, premium HTML dashboard showcasing retrieval results, scene confidences, and structured match metrics.
```bash
python -m eval.eval_queries
```
* The regenerated HTML dashboard is saved to:
  `eval/results/results.html`

### D. Run Unit Tests
Execute the test suite to verify classification parsing, structured ranking, and empty-result fallback logic:
```bash
python -m unittest discover -s tests -p "*.py"
```

---

## 3. Architecture Summary

The Fashion & Context Retrieval system implements a **hybrid structured + dense retrieval** approach to address the inherent compositionality weaknesses of standard vision-language models like CLIP. 

### The Compositionality Problem
Vanilla CLIP encodes an entire image and an entire text query into unified, high-dimensional vectors and compares them via cosine similarity. Because it lacks spatial awareness and explicit object-attribute association, CLIP operates as a "bag-of-concepts" matcher. It struggles to distinguish between queries like *"red shirt and blue pants"* and *"blue shirt and red pants"*, frequently leaking color attributes onto neighboring garments.

### The Hybrid Solution
To solve attribute binding, the system separates the visual content into isolated structural entities before running zero-shot classification:
1. **Garment Cropping**: Using bounding boxes from the dataset, individual garment regions are cropped out with a slight padding margin. This physically isolates the garments so attributes cannot leak.
2. **Independent Zero-Shot Classification**: Each crop is fed independently to CLIP for category and color zero-shot classification. These extraction results are stored in a relational SQLite table (`attributes.db`), ensuring structured database-level compositionality.
3. **Whole-Image Scene Tagging**: Full images are classified against a fixed scene vocabulary (`office`, `urban street`, `park`, `home interior`).
4. **Global Dense Embeddings**: A whole-image embedding is generated and stored in a FAISS index to support stylistic or contextual search queries that do not reduce cleanly to structured attributes (e.g., *"casual weekend outfit"*).
5. **Hybrid Scoring Engine**: Queries are parsed into structured filters (colors, categories, scenes) and matched against the SQLite records, while the dense embedding is compared with the query text. A weighted combination determines the final rank. If a query is too specific and the structured filter yields zero matches, the system gracefully soft-falls back to dense-only CLIP similarity.

---

## 4. Known Limitations

* **Overlapping Bounding Boxes**: Fashionpedia annotations include both full-garment bounding boxes (e.g., a jacket) and overlapping sub-region parts (e.g., collar, sleeve, lapel). Since crop classifier models will force-classify these parts as full garments, the system implements a strict semantic whitelist filter based on `CATEGORY_VOCAB`. This filter discards sub-region parts and non-modeled accessories (shoes, bags, glasses), retaining only the 14 canonical categories defined in the vocabulary.
* **Scene Classification Vocabulary Bias**: The scene label `"office"` acts as a default category for formal outfits (e.g., suits, blazers) because the dataset contains almost no true office photography. Visual verification of candidates via a manually curated test set confirmed that high-confidence office predictions actually depict red carpet events, studio backdrops, or fashion runways. The classifier achieves 9/9 accuracy on the remaining scenes (street, park, home), confirming this behavior is a dataset/vocabulary bias rather than a bug.
* **Query 5 Fallback Behavior**: Query 5 (*"A red tie and a white shirt in a formal setting"*) triggers the dense-only fallback path. Querying the SQLite database confirms that no image in the 500-image subsample contains both a red tie and a white shirt simultaneously. The fallback behavior is functioning as designed, ensuring a high-quality visual match is still returned.

---

## 5. Repository Structure

```
fashion-retrieval/
├── README.md                      # Setup, execution, and architecture documentation
├── requirements.txt               # Pinned Python package dependencies
├── config.py                      # Core configuration: vocabs, paths, and search weights
├── data/
│   ├── raw/
│   │   ├── images/                # Raw Fashionpedia images (user-supplied)
│   │   └── annotations/           # instances_attributes_val2020.json (user-supplied)
│   └── processed/
│       ├── faiss_index.bin        # Binary FAISS index of global image embeddings
│       ├── attributes.db          # SQLite database containing image metadata & garment crops
│       └── id_mapping.json        # FAISS row index-to-image_id translation map
├── indexer/
│   ├── __init__.py
│   ├── load_annotations.py        # Parses JSON annotations & filters categories/parts
│   ├── crop_garments.py           # Extracts padded garment crops from bboxes
│   ├── classify_crop.py           # CLIP zero-shot classification for garment category & color
│   ├── classify_scene.py          # CLIP zero-shot scene classification
│   ├── embed_image.py             # Generates global CLIP image embeddings
│   ├── build_index.py             # Orchestrates the indexing loop with checkpointing
│   └── run_indexer.py             # CLI indexing entrypoint
├── retriever/
│   ├── __init__.py
│   ├── query_parser.py            # Extracts structured entities & style queries
│   ├── search.py                  # Implements hybrid scoring & soft-fallback logic
│   ├── run_query.py               # CLI search entrypoint
├── eval/
│   ├── eval_queries.py            # Executes benchmark queries & generates HTML dashboard
│   ├── test_scene_prompts.py      # Standalone script comparing scene prompt variants
│   ├── test_curated_accuracy.py   # Standalone accuracy validation on manually verified scenes
│   └── results/
│       └── results.html           # Main evaluation HTML dashboard
├── tests/
│   ├── test_indexer.py            # Unit tests for loaders, croppers, and classifiers
│   └── test_retriever.py          # Unit tests for query parsers and search rankers
└── master.md                      # Core product requirements and build specification
```

---

## 6. Project Configuration Note

All system logic in `indexer/` and `retriever/` is fully decoupled from the underlying dataset and hardware configuration:
* Paths, filenames, target image counts, and checkpoints are stored in `config.py`.
* Vocabularies (`COLOR_VOCAB`, `CATEGORY_VOCAB`, `SCENE_VOCAB`) and prompt templates are defined in `config.py`.
* Query scoring weights (`WEIGHT_STRUCTURED`, `WEIGHT_SCENE`, `WEIGHT_DENSE`) and the fallback threshold are central constants. 
* Changing the target dataset size, swapping the underlying CLIP model (e.g., `openai/clip-vit-base-patch32`), or tuning search weights only requires editing `config.py`, making the codebase clean, modular, and highly maintainable.
