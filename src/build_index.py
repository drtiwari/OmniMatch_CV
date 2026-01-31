# src/build_index.py
import os
import faiss
import json
import yaml
import numpy as np
from PIL import Image
from src.img_preprocessing import preprocess
from src.embedder import ProductionEmbedder


def build_production_index(config_path):
    """
    Builds a FAISS index using settings defined in a YAML config file.
    """
    # 1. Load Configuration
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # 2. Extract specific values from nested YAML structure
    model_name = cfg["model"]["name"]
    cache_dir = cfg["model"]["cache_dir"]
    batch_size = cfg["model"]["batch_size"]

    train_dir = cfg["paths"]["train_dir"]
    index_dir = cfg["paths"]["index_dir"]

    # 3. Initialize Production Components
    os.makedirs(index_dir, exist_ok=True)
    embedder = ProductionEmbedder(model_name, cache_dir)

    image_paths = [
        os.path.join(train_dir, f)
        for f in os.listdir(train_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    if not image_paths:
        print(f"Error: No images found in {train_dir}")
        return

    all_embeddings = []
    metadata = []

    print(f"Indexing {len(image_paths)} reference images from {train_dir}...")

    # 4. Batched Processing for GPU efficiency
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        batch_images = []

        for p in batch_paths:
            img = Image.open(p).convert("RGB")
            # Apply same production preprocessing used in detection
            # batch_images.append(preprocess(img))
            batch_images.append(img)
            metadata.append(os.path.basename(p))

        embeddings = embedder.embed_batch(batch_images)
        all_embeddings.append(embeddings)

    # 5. Finalize FAISS Index
    final_embeddings = np.vstack(all_embeddings).astype("float32")
    dim = final_embeddings.shape[1]

    # Inner Product index for Cosine Similarity
    index = faiss.IndexFlatIP(dim)
    index.add(final_embeddings)

    # Save Artifacts
    faiss.write_index(index, os.path.join(index_dir, "gallery.index"))
    with open(os.path.join(index_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f)

    print(f"Indexing complete. Files saved to {index_dir}")


if __name__ == "__main__":
    # Point this to your config file path
    CONFIG_FILE = "app/config.yaml"
    build_production_index(CONFIG_FILE)
