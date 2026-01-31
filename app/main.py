import os
import yaml
from PIL import Image
from src.embedder import ProductionEmbedder
from app.pipeline import DetectionPipeline


def main():
    # 1. Load configuration from YAML
    config_path = "app/config.yaml"
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # 2. Extract configuration values
    model_name = cfg["model"]["name"]
    cache_dir = cfg["model"]["cache_dir"]
    output_dir = cfg["paths"]["output_dir"]
    test_dir = cfg["paths"]["test_dir"]

    # 3. Initialize Production Components
    # ProductionEmbedder handles GPU batching
    embedder = ProductionEmbedder(model_name, cache_dir)

    # DetectionPipeline manages sliding windows and NMS
    pipeline = DetectionPipeline(config_path, embedder)

    # 4. Setup and Load the Search Index
    # Ensure build_index.py was run first to generate these artifacts
    try:
        pipeline.load_index()
    except FileNotFoundError as e:
        print(f"Error: {e}. Please run 'python -m src.build_index' first.")
        return

    # 5. Execute Detection on a Target Image
    # Note: In production, 'detect_from_pil' is preferred for speed
    test_img = Image.open(test_dir).convert("RGB")
    results = pipeline.detect_from_pil(test_img)

    # 6. Output Results
    print(f"--- Detection Results for {os.path.basename(test_dir)} ---")
    print(f"Found {len(results)} distinct objects after NMS.")
    for i, (x1, y1, x2, y2, score) in enumerate(results):
        print(f"[{i}] Box: ({x1}, {y1}, {x2}, {y2}) | Confidence: {score:.4f}")


if __name__ == "__main__":
    main()
