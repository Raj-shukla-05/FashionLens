import os
import json
import logging
from pathlib import Path
from retriever.search import FashionRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting."
]

def generate_html_dashboard(all_results: list, output_path: Path):
    """
    Generates a beautiful modern dark-mode HTML dashboard showcasing search results.
    """
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fashion & Context Retrieval - Evaluation Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base: #0b0f19;
            --bg-surface: #151d30;
            --bg-card: #1f2a45;
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --accent-cyan: #06b6d4;
            --accent-purple: #a855f7;
            --accent-success: #10b981;
            --border-color: #334155;
            --gradient-accent: linear-gradient(135deg, var(--accent-cyan), var(--accent-purple));
        }
        
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        
        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-base);
            color: var(--text-primary);
            padding: 2.5rem;
            line-height: 1.5;
        }
        
        h1, h2, h3 {
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
        }
        
        header {
            max-width: 1200px;
            margin: 0 auto 3rem auto;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 2rem;
        }
        
        .header-title {
            font-size: 2.5rem;
            background: var(--gradient-accent);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }
        
        .header-subtitle {
            color: var(--text-secondary);
            font-size: 1.1rem;
        }
        
        .dashboard-container {
            max-width: 1200px;
            margin: 0 auto;
            display: flex;
            flex-direction: column;
            gap: 3rem;
        }
        
        .query-card {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-color);
            border-radius: 1rem;
            padding: 2rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        
        .query-card:hover {
            border-color: var(--accent-cyan);
        }
        
        .query-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            margin-bottom: 1.5rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
            padding-bottom: 1rem;
        }
        
        .query-text {
            font-size: 1.4rem;
            color: var(--text-primary);
            font-weight: 600;
        }
        
        .query-number {
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--accent-cyan);
            font-weight: 700;
        }
        
        .query-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem;
            margin-bottom: 2rem;
        }
        
        .meta-badge {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 2rem;
            padding: 0.4rem 1rem;
            font-size: 0.85rem;
            color: var(--text-secondary);
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        
        .meta-badge strong {
            color: var(--text-primary);
        }
        
        .results-grid {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 1.25rem;
        }
        
        .result-item {
            background-color: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: 0.75rem;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            transition: transform 0.3s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.3s ease;
        }
        
        .result-item:hover {
            transform: translateY(-5px);
            box-shadow: 0 12px 24px rgba(0, 0, 0, 0.4);
            border-color: rgba(6, 182, 212, 0.5);
        }
        
        .image-wrapper {
            position: relative;
            width: 100%;
            padding-top: 133%; /* 3:4 aspect ratio */
            background-color: #000;
            overflow: hidden;
        }
        
        .image-wrapper img {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: cover;
        }
        
        .result-badge {
            position: absolute;
            top: 0.5rem;
            left: 0.5rem;
            background-color: rgba(11, 15, 25, 0.85);
            backdrop-filter: blur(4px);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: #fff;
            padding: 0.2rem 0.6rem;
            border-radius: 0.25rem;
            font-size: 0.75rem;
            font-weight: 700;
            z-index: 10;
        }
        
        .fallback-indicator {
            position: absolute;
            top: 0.5rem;
            right: 0.5rem;
            background-color: rgba(239, 68, 68, 0.9);
            color: #fff;
            padding: 0.2rem 0.5rem;
            border-radius: 0.25rem;
            font-size: 0.65rem;
            font-weight: 700;
            text-transform: uppercase;
            z-index: 10;
        }
        
        .result-details {
            padding: 1rem;
            display: flex;
            flex-direction: column;
            flex-grow: 1;
        }
        
        .score-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.75rem;
        }
        
        .score-value {
            font-size: 1.15rem;
            font-weight: 700;
            color: var(--accent-cyan);
            font-family: 'Outfit', sans-serif;
        }
        
        .image-id {
            font-size: 0.75rem;
            color: var(--text-secondary);
        }
        
        .component-scores {
            font-size: 0.7rem;
            color: var(--text-secondary);
            border-top: 1px solid rgba(255, 255, 255, 0.05);
            padding-top: 0.5rem;
            margin-bottom: 0.75rem;
            display: flex;
            flex-direction: column;
            gap: 0.15rem;
        }
        
        .scene-tag {
            background-color: rgba(168, 85, 247, 0.15);
            border: 1px solid rgba(168, 85, 247, 0.3);
            color: #d8b4fe;
            padding: 0.25rem 0.5rem;
            border-radius: 0.25rem;
            font-size: 0.75rem;
            margin-bottom: 0.75rem;
            text-align: center;
            font-weight: 500;
        }
        
        .garment-list {
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
            margin-top: auto;
        }
        
        .garment-tag {
            font-size: 0.72rem;
            background-color: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 0.25rem;
            padding: 0.25rem 0.4rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .garment-tag span {
            color: var(--text-primary);
        }
        
        .garment-tag strong {
            color: var(--accent-success);
        }
    </style>
</head>
<body>
    <header>
        <h1 class="header-title">Fashion & Context Retrieval</h1>
        <p class="header-subtitle">Hybrid Search Evaluation Dashboard • 5 Target Queries on 500-Image Dataset</p>
    </header>
    <div class="dashboard-container">
"""

    for query_idx, res in enumerate(all_results):
        parsed = res["parsed"]
        results = res["results"]
        
        colors_str = ", ".join(parsed["colors"]) if parsed["colors"] else "None"
        cats_str = ", ".join(parsed["categories"]) if parsed["categories"] else "None"
        scene_str = parsed["scene"] if parsed["scene"] else "None"
        
        html_content += f"""
        <!-- Query Card {query_idx + 1} -->
        <div class="query-card">
            <div class="query-header">
                <div>
                    <span class="query-number">Query {query_idx + 1}</span>
                    <h2 class="query-text">"{res['query']}"</h2>
                </div>
            </div>
            
            <div class="query-meta">
                <div class="meta-badge">
                    <span>Parsed Colors:</span>
                    <strong>{colors_str}</strong>
                </div>
                <div class="meta-badge">
                    <span>Parsed Categories:</span>
                    <strong>{cats_str}</strong>
                </div>
                <div class="meta-badge">
                    <span>Parsed Scene:</span>
                    <strong>{scene_str}</strong>
                </div>
            </div>
            
            <div class="results-grid">
"""
        
        for rank, r in enumerate(results):
            fallback_html = '<span class="fallback-indicator">Fallback</span>' if r.get("is_fallback") else ''
            
            # Use file:/// prefix for local files
            img_url = f"file:///{r['file_path'].replace(os.sep, '/')}"
            img_filename = os.path.basename(r["file_path"])
            
            # Format component scores
            comp_html = f"""
                <div class="component-scores">
                    <div>Struct Score: {r['structured_score']:.2f}</div>
                    <div>Scene Score: {r['scene_score']:.2f}</div>
                    <div>Dense Score: {r['dense_score']:.2f}</div>
                </div>
            """
            
            # Build garments list
            garment_tags_html = ""
            for g in r["garments"][:3]:  # Show top 3 garments to fit card
                garment_tags_html += f"""
                <div class="garment-tag">
                    <span>{g['color']} {g['category']}</span>
                </div>
                """
            if not r["garments"]:
                garment_tags_html = '<div class="garment-tag"><span>No garments detected</span></div>'
                
            html_content += f"""
                <!-- Rank {rank + 1} -->
                <div class="result-item">
                    <div class="image-wrapper">
                        {fallback_html}
                        <span class="result-badge">Rank {rank + 1}</span>
                        <img src="{img_url}" alt="Rank {rank + 1} Image" onerror="this.src='https://images.unsplash.com/photo-1515886657613-9f3515b0c78f?w=400';">
                    </div>
                    <div class="result-details">
                        <div class="score-row">
                            <span class="score-value">{r['score']:.4f}</span>
                            <span class="image-id">ID: {r['image_id']}</span>
                        </div>
                        <div class="scene-tag">Scene: {r['scene']}</div>
                        {comp_html}
                        <div class="garment-list">
                            {garment_tags_html}
                        </div>
                    </div>
                </div>
"""
            
        html_content += """
            </div>
        </div>
"""

    html_content += """
    </div>
</body>
</html>
"""

    os.makedirs(output_path.parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    logger.info(f"Dashboard saved successfully to {output_path}")

def main():
    logger.info("Initializing retriever to run evaluation queries...")
    retriever = FashionRetriever()
    
    all_results = []
    
    for idx, query in enumerate(QUERIES):
        logger.info(f"Evaluating Query {idx+1}: '{query}'")
        # Run search to get top 5 results
        results = retriever.search(query, top_k=5)
        parsed = retriever.parser.parse_query(query)
        
        all_results.append({
            "query": query,
            "parsed": parsed,
            "results": results
        })
        
        print(f"\n==================== QUERY {idx+1}: '{query}' ====================")
        print(f"Parsed Slots: colors={parsed['colors']}, categories={parsed['categories']}, scene={parsed['scene']}")
        print(f"Garment Pairs: {parsed['garment_pairs']}")
        print("Top 5 Matches:")
        for rank, r in enumerate(results):
            fallback_ind = " [FALLBACK]" if r.get("is_fallback") else ""
            print(f"  Rank {rank+1}: Image ID {r['image_id']} (Score: {r['score']:.4f}){fallback_ind}")
            print(f"    Path: {r['file_path']}")
            print(f"    Scene: {r['scene']} (conf: {r['scene_confidence']:.2f})")
            print(f"    Garments:")
            for g in r["garments"]:
                print(f"      - {g['color']} {g['category']}")
                
    # Define outputs
    workspace_html_path = Path("eval/results/results.html")
    generate_html_dashboard(all_results, workspace_html_path)

if __name__ == "__main__":
    main()
