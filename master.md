# Master Build Spec — Multimodal Fashion & Context Retrieval

**Purpose of this document:** This is a complete, self-contained build spec for a multimodal fashion & context retrieval system.

**Note on using this with Antigravity specifically:** paste this file's content into the task/goal input
when starting a new workspace, or drop it into the project root as `master.md` and instruct the agent to
read it before writing any code and follow it as the build spec. Ask it to work through Section 5 (Step-by-
Step Build Order) sequentially rather than trying to generate the whole repo in one pass — this makes it
much easier to review and course-correct each module before moving to the next.

---

## 0. Before You Start (things Raj must do manually — the coding agent cannot do these)

1. **Download the dataset manually.** Fashionpedia's images are hosted on an S3 bucket
   (`https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip`), which is not reachable via
   package-manager proxies in most sandboxed coding environments. Download it yourself and unzip it into
   `data/raw/images/` inside the project folder (create the project folder first, then extract into it —
   don't extract somewhere else and move it later). **Check after extracting** whether the zip produced a
   nested subfolder (e.g. `images/val_test2020/*.jpg`) — if so, either flatten it or set the correct path
   in `config.py`; don't assume the `.jpg` files land directly inside `images/`.
2. **Download the annotation file.** Direct link (found on S3, not prominently linked from the GitHub
   README):
   ```
   https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json
   ```
   Download it (browser, or `curl -o instances_attributes_val2020.json <url>`, or PowerShell
   `Invoke-WebRequest -Uri <url> -OutFile instances_attributes_val2020.json`) and place it at
   `data/raw/annotations/instances_attributes_val2020.json`. This file has bounding boxes, segmentation
   masks, category labels, and attribute labels per garment — we use it for **crop geometry only**, not
   for its labels (see Section 3, this is a deliberate design choice).
3. **Confirm Python version.** Python 3.11 confirmed. Have `pip` and ideally a virtualenv/conda tool available.
4. **Hardware confirmed: CPU-only.** Intel Core i5-8265U @ 1.60GHz (4 cores / 8 threads, integrated Intel
   UHD 620 graphics, no CUDA). This is a modest mobile CPU — see Section 2 for the specific model size and
   batch size implications. Do not let the agent default to a GPU-oriented config.
5. **No paid API key needed.** The required build is 100% rule-based/local — no LLM API calls at runtime,
   no API key setup, no billing to think about.
6. **Disk space:** ~3–5 GB free (raw images + embeddings + FAISS index + model weights).
7. **Internet access during setup** for `pip install` and first-run model weight downloads (CLIP weights are
   ~350–600MB depending on variant).

Give your coding agent this file. Items 1–4 above are already resolved — no need to re-ask.

---

## 1. Project Overview (context for the coding agent)

Build a search engine that retrieves fashion images from natural language queries, e.g. *"A person in a
bright yellow raincoat"* or *"A red tie and a white shirt in a formal setting."* The two deliverables are:

- **Part A — Indexer:** processes raw images into a searchable representation.
- **Part B — Retriever:** takes a text query, returns top-k matching images.

The grading rubric explicitly rewards **ML reasoning over engineering effort**. Do not build a custom vector
database. Do not over-engineer the indexing pipeline. The one thing that must be excellent is the retrieval
*logic* — specifically, solving CLIP's compositionality weakness (see Section 3).

---

## 2. Tech Stack (fixed decisions — do not substitute without reason)

| Component | Choice | Why |
|---|---|---|
| Hardware | CPU-only: Intel i5-8265U, 4c/8t, 1.60GHz, no CUDA | confirmed — every model/batch choice below is tuned for this |
| Embedding model | `open_clip` or HF `transformers` CLIP, `ViT-B/32` (~150M params) | Do NOT use `ViT-L/14` — on this CPU it would be several times slower for marginal accuracy gain; `ViT-B/32` is the right tradeoff |
| Target dataset size | **500 images** (not 1000) | On a 4c/8t CPU, indexing includes one global-image embedding pass plus one forward pass per garment crop (often 2–4 crops/image), so real throughput is closer to 1000–2000 total CLIP forward passes even at 500 images. Start at 500; only scale up once the pipeline is verified working end-to-end |
| Batch size | 8–16 for embedding calls, not larger | Larger batches don't parallelize well without a GPU and mainly just increase memory pressure; keep it modest and rely on `tqdm` progress rather than trying to maximize throughput |
| Torch threading | Explicitly set `torch.set_num_threads()` to match physical cores (try 4) in a startup config, rather than leaving default | Avoids oversubscription slowdowns common on hyperthreaded 4c/8t chips |
| Vector storage | FAISS (`IndexFlatIP`, cosine via normalized vectors) | Fast, no server needed, trivially swappable for `IndexHNSWFlat` later to gesture at scale — explicitly recommended by the assignment ("pick the easiest") |
| Structured attribute storage | SQLite (single file, `attributes.db`) | Zero setup, queryable, avoids reinventing a DB; more defensible than a flat JSON for "would this scale" discussion |
| Query parsing | Rule-based keyword/synonym matcher (default, and the one actually used for this build) + optional LLM-based parser as a documented-but-unimplemented future-work item | Rule-based must work with zero external dependencies and zero API cost — this is the required path. An LLM parser (e.g. via Gemini, since Antigravity's underlying model can be called directly, or the Claude API) is worth one paragraph in the write-up's future-work section, but do not spend build time wiring up API keys/billing for this assignment |
| Language | Python 3.11 | confirmed |
| Dependency management | `requirements.txt`, pinned versions | reproducibility |

---

## 3. Core ML Design Decision — READ THIS BEFORE WRITING ANY CODE

**The problem:** Vanilla CLIP encodes an entire image into one vector and an entire sentence into one
vector, and compares them by cosine similarity. It has no notion of *which attribute binds to which object*.
This means "red shirt, blue pants" and "blue shirt, red pants" can end up nearly indistinguishable in
embedding space, because CLIP is essentially doing bag-of-concepts matching, not compositional matching.
This is the single most important thing to fix and to explain well in the write-up.

**The fix — hybrid structured + dense retrieval:**

For every image, extract:
1. **Global CLIP embedding** of the whole image (for style/vibe queries like "casual weekend outfit" that
   don't decompose cleanly into attributes).
2. **Per-garment structured records**: for each garment detected in the image, crop it out and independently
   classify (a) garment category and (b) dominant color, **using CLIP zero-shot classification run
   separately on each crop**. Cropping first is what fixes attribute binding — if you classify color on the
   *crop* of just the shirt, "red" can't leak onto the pants.
3. **Scene/environment tag** for the whole image via CLIP zero-shot against a fixed label set
   (`office`, `urban street`, `park`, `home interior`).

**Important nuance for zero-shot capability (this is graded explicitly):** Fashionpedia's own annotation
labels are used ONLY for bounding box / segmentation geometry (i.e., "here is where a garment is in the
image"), never as the ground-truth category or color label. The category and color are independently
re-derived via CLIP zero-shot on the crop. This is a deliberate design choice: it means the system's
labeling logic makes no assumption about labeled data and would work identically on a totally unlabeled
1M-image dataset (relevant to the "scalability" and "zero-shot" grading criteria) — you'd just need to swap
the bbox source from Fashionpedia's ground truth to a generic person/garment detector. Document this
substitution point clearly in code comments and the write-up.

**At retrieval time:**
1. Parse the natural language query into slots: `{garment: [...], color: [...], scene: str|None, style_free_text: str}`.
2. Score every image as a weighted combination of:
   - **Structured match score**: does the image have a garment-crop record matching the parsed
     garment+color combination? (this solves compositionality)
   - **Scene match score**: does the image's scene tag match the parsed scene?
   - **Dense score**: cosine similarity between the global CLIP embedding and the full query text embedding
     (this handles vibe/style queries that don't reduce to attributes, e.g. "casual weekend outfit for a
     city walk")
3. Combine with tunable weights (e.g. `final_score = 0.5*structured + 0.2*scene + 0.3*dense`), default to
   sensible starting weights, expose as a config constant, not hardcoded inline.
4. If structured filtering returns zero results (query too specific / vocabulary mismatch), fall back to
   dense-only ranking rather than returning nothing. **Never return an empty result set silently.**

---

## 4. Repository Structure

```
fashion-retrieval/
├── README.md
├── requirements.txt
├── config.py                      # all hyperparameters, paths, weights, color/category vocab
├── data/
│   ├── raw/
│   │   ├── images/                # unzipped Fashionpedia images (user-provided)
│   │   └── annotations/           # instances_attributes_val2020.json (user-provided)
│   └── processed/
│       ├── faiss_index.bin
│       ├── attributes.db          # SQLite: image_id, garment records, scene tag
│       └── id_mapping.json        # FAISS row index -> image_id -> file path
├── indexer/
│   ├── __init__.py
│   ├── load_annotations.py        # parse Fashionpedia JSON, subsample to 500 images (fixed target, see Section 2)
│   ├── crop_garments.py           # use bbox/segmentation to crop each garment
│   ├── classify_crop.py           # CLIP zero-shot: category + color per crop
│   ├── classify_scene.py          # CLIP zero-shot: scene tag for full image
│   ├── embed_image.py             # global CLIP embedding, whole image
│   ├── build_index.py             # orchestrates the above, writes FAISS + SQLite
│   └── run_indexer.py             # CLI entrypoint: `python -m indexer.run_indexer`
├── retriever/
│   ├── __init__.py
│   ├── query_parser.py            # rule-based parser (no external API dependency)
│   ├── search.py                  # hybrid scoring logic, returns top-k
│   ├── run_query.py               # CLI entrypoint: `python -m retriever.run_query --query "..."`
├── eval/
│   ├── eval_queries.py            # runs the 5 assignment queries, saves result grids as PNGs
│   └── results/                   # output images/grids for the write-up
├── notebooks/                     # optional, exploratory only, not part of the graded pipeline
└── tests/
    ├── test_indexer.py
    └── test_retriever.py
```

Logic must be fully separated from data — no hardcoded file paths inside indexer/retriever logic modules;
everything routes through `config.py`.

---

## 5. Step-by-Step Build Order

### Step 1 — Environment & scaffolding
- Create the repo structure above.
- `requirements.txt`: pin `torch`, `open-clip-torch` (or `transformers`), `faiss-cpu`, `pillow`, `numpy`,
  `scikit-learn`, `tqdm`, `sqlite3` (stdlib, no pin needed). No LLM API client package needed.
- `config.py` should define: `DATA_DIR`, `N_IMAGES_TARGET` (default 500), `CLIP_MODEL_NAME`, `DEVICE`
  (auto-detect CUDA, fallback CPU), `COLOR_VOCAB` (canonical color list — see Section 6 edge cases),
  `CATEGORY_VOCAB` (condensed Fashionpedia category list relevant to the assignment: blazer, button-down
  shirt, t-shirt, hoodie, coat/outerwear, tie, dress, pants, skirt, etc.), `SCENE_VOCAB` (office, urban
  street, park, home interior), scoring weights.

### Step 2 — `indexer/load_annotations.py`
- Parse the Fashionpedia annotation JSON.
- Subsample deterministically (fixed random seed) to the target image count (500). Prefer subsampling
  in a way that keeps class/scene diversity if possible — don't just take the first N.
- For each retained image, extract bounding boxes (and segmentation polygons if using them) per garment
  instance — geometry only, discard the provided category/attribute labels per the Section 3 design decision.

### Step 3 — `indexer/crop_garments.py`
- Given an image + bbox list, produce cropped PIL images per garment, with a small padding margin (~5–10%)
  around the box so context isn't fully lost.
- Handle degenerate boxes (near-zero width/height) — skip and log, don't crash.

### Step 4 — `indexer/classify_crop.py` and `classify_scene.py`
- Zero-shot classify each crop against `CATEGORY_VOCAB` and `COLOR_VOCAB` using CLIP text-image similarity
  with prompt templates (e.g. `"a photo of a {color} {category}"` scored jointly, or two independent
  classification passes — document which approach and why in code comments).
- Zero-shot classify the *whole image* against `SCENE_VOCAB` similarly.
- Store confidence scores alongside labels — needed for the fallback logic in Section 3, step 4.

### Step 5 — `indexer/embed_image.py`
- Compute and L2-normalize the global CLIP image embedding for the full (uncropped) image.

### Step 6 — `indexer/build_index.py` + `run_indexer.py`
- Orchestrate steps 2–5 over the subsampled dataset with a progress bar.
- Write global embeddings into a FAISS `IndexFlatIP` (cosine via pre-normalization), persist to
  `data/processed/faiss_index.bin`.
- Write structured per-garment records + scene tags into `attributes.db` (SQLite), keyed by `image_id`.
- Write `id_mapping.json` linking FAISS row index ↔ `image_id` ↔ file path.
- Must be resumable/idempotent — if interrupted, re-running shouldn't reprocess already-completed images
  (check for existing DB rows first).

### Step 7 — `retriever/query_parser.py`
- Rule-based parser (the only implementation required — no external API, no dependency on any LLM
  provider): keyword + synonym matching against `COLOR_VOCAB`, `CATEGORY_VOCAB`, `SCENE_VOCAB` (e.g. "navy"
  → "blue", "office" and "workplace" → "office" scene). Also apply the CLIP-text-embedding soft-fallback
  described in Section 6 for terms outside the fixed vocab.
- Return a structured dict: `{colors: [...], categories: [...], scene: str|None, raw_query: str}`.
- Do not build an LLM-based parser implementation for this assignment — no API budget is assumed. Note it
  in the code as a clearly marked extension point (e.g. a `parse_query()` function signature that a future
  LLM-backed implementation could drop in behind), and mention it as one line of future work in the PDF,
  but the working, tested system must be 100% rule-based end to end.

### Step 8 — `retriever/search.py`
- Implement the hybrid scoring described in Section 3.
- Query the SQLite structured records for garment/color/scene matches; query FAISS for dense similarity
  against the full raw query text embedding.
- Combine, sort, return top-k with file paths and per-component scores (useful for debugging and for the
  write-up's qualitative analysis).
- Implement the empty-result fallback (dense-only reranking).

### Step 9 — `eval/eval_queries.py`
- Run the 5 assignment evaluation queries verbatim.
- For each, save a labeled image grid (top-5 or top-10 results) as a PNG in `eval/results/`, plus a text
  log of scores. These are what go into the PDF write-up as qualitative evidence.

### Step 10 — Tests
- `tests/test_indexer.py`: crop degenerate-box handling, subsampling determinism, resumability.
- `tests/test_retriever.py`: parser correctly extracts slots for the 5 assignment queries; empty-result
  fallback triggers correctly on a deliberately nonsense query.

### Step 11 — README
- Setup instructions, how to run indexer, how to run a query, how to run eval, and a short paragraph
  restating the Section 3 design rationale (this doubles as prep material for the PDF write-up).

---

## 6. Edge Cases — must all be explicitly handled, not just "hopefully won't happen"

- **No garments detected in an image**: fall back to using the whole image as a single "garment" crop, or
  skip garment-level records for that image and rely on the global embedding only at retrieval time. Do not
  crash the indexing run.
- **Corrupted / unreadable image files**: wrap image loading in try/except, log and skip, continue the batch.
- **Multiple people/garments of the same category in one image** (e.g. two people both wearing shirts):
  store each garment instance as a separate row in `attributes.db`, all linked to the same `image_id`;
  dedupe by `image_id` when returning final results so the same image isn't shown twice.
- **Ambiguous/synonymous color or category terms** in queries ("navy," "maroon," "jumper" vs "sweater"):
  maintain a canonical vocabulary + synonym mapping in `config.py`, not scattered in code.
- **Open-vocabulary query terms not in the fixed vocab lists** (e.g. user queries "olive green windbreaker"
  and neither term is in your vocab): don't only rely on exact string match against `CATEGORY_VOCAB` /
  `COLOR_VOCAB` — also compute a CLIP text-embedding similarity between the query phrase and the closest
  vocab entries as a soft fallback, so near-vocabulary terms still work. Document this as the system's
  answer to the "zero-shot" grading criterion.
- **Structured filter returns zero matches**: fall back to dense-only similarity ranking over the full
  index rather than returning nothing (Section 3, step 4).
- **CPU-only environment (confirmed for this build — i5-8265U, 4c/8t, no CUDA)**: default to `ViT-B/32`,
  batch size 8–16, `torch.set_num_threads(4)`; log an estimated time remaining (via `tqdm`) so a 500-image
  indexing run's duration is visible rather than silent; if it's clearly going to take an unreasonably long
  time (many tens of minutes), log a warning suggesting the user reduce `N_IMAGES_TARGET` further rather
  than let it run silently in the background with no feedback.
- **Reproducibility**: fixed random seed for subsampling; pin dependency versions in `requirements.txt`.
- **Re-running the indexer**: must be idempotent/resumable (see Step 6) — don't force a full reprocess on
  every run.
- **Scaling claim (1M images)**: current `IndexFlatIP` is exact but O(n) per query; note in code comments
  and the write-up that swapping to `IndexHNSWFlat` or `IndexIVFPQ` is a one-line change for approximate
  nearest neighbor search at scale, and that the structured SQLite lookup would need an index on
  `(category, color, scene)` columns (mention adding this via `CREATE INDEX`) to stay fast at 1M rows.
- **No LLM API dependency anywhere in the required system**: the whole pipeline (indexer + retriever) must
  run fully offline after initial model-weight and dataset downloads — no runtime calls to any paid API.
  This keeps the assignment buildable and testable with zero ongoing API cost.

---

## 7. Mapping to the 5 Assignment Evaluation Queries (sanity check while building)

| # | Query | Primary scoring path |
|---|---|---|
| 1 | "A person in a bright yellow raincoat." | Structured: category=outerwear/raincoat, color=yellow |
| 2 | "Professional business attire inside a modern office." | Structured category (blazer/button-down) + scene=office |
| 3 | "Someone wearing a blue shirt sitting on a park bench." | Structured: category=shirt, color=blue + scene=park |
| 4 | "Casual weekend outfit for a city walk." | Mostly dense/global embedding (style inference, no hard attributes) + scene=urban street as soft signal |
| 5 | "A red tie and a white shirt in a formal setting." | Structured: two garment matches (tie=red, shirt=white) — the core compositionality test |

If query 5 fails (returns images where colors are swapped or only one garment matches), that's the signal
the structured per-crop pipeline isn't working correctly — debug there first.

---

## 8. Deliverables Checklist (for the final PDF, not code, but keep this in mind while building)

1. Approaches considered + tradeoffs (vanilla CLIP fine-tune vs. structured hybrid vs. training a custom
   compositional model from scratch — the last is out of scope given time/data, explain why).
2. Write-up on the chosen hybrid architecture and specifically how it solves attribute binding.
3. GitHub repo link (this codebase).
4. Future work: (a) extending to real locations/cities/weather — e.g. reverse geocoding scene tags, adding
   a weather classifier or metadata join; (b) improving precision — e.g. fine-tuning CLIP on Fashionpedia's
   fine-grained attributes contrastively, adding a learned re-ranker on top of the hybrid score, using a
   proper open-vocabulary detector (Grounding DINO) instead of Fashionpedia ground-truth boxes for garment
   localization at index time.

---

## 9. What NOT to do

- Do not build a custom vector database or ANN index from scratch.
- Do not spend disproportionate time on a fancy web UI — a CLI or minimal script that prints/saves top-k
  results is sufficient; this is not graded on UI polish.
- Do not fine-tune a large model from scratch given the time/data constraints — this would be a
  future-work item, not part of the actual deliverable, and doing so would be time badly spent relative to
  what's graded.
- Do not use Fashionpedia's attribute *labels* directly as your classification output — only its
  bounding/segmentation geometry (Section 3). Using the ground-truth labels directly would defeat the
  zero-shot capability the assignment is explicitly testing for.
