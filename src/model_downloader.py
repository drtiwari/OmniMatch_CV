# model_downloader.py
import os
import yaml
from transformers import AutoImageProcessor, AutoModel


def download_foundation_model(config_path="app/config.yaml"):
    """
    Downloads and caches the model and processor locally.
    This ensures the weights are available offline for the production container.
    """
    # 1. Load configuration
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["name"]
    cache_dir = cfg["model"]["cache_dir"]

    print(f"--- Model Downloader ---")
    print(f"Target Model: {model_name}")
    print(f"Local Cache:  {cache_dir}")

    # Ensure cache directory exists
    os.makedirs(cache_dir, exist_ok=True)

    # 2. Download Image Processor
    print("Downloading Image Processor...")
    AutoImageProcessor.from_pretrained(model_name, cache_dir=cache_dir, use_fast=True)

    # 3. Download Model Weights
    print("Downloading Foundation Model Weights (this may take a few minutes)...")
    AutoModel.from_pretrained(model_name, cache_dir=cache_dir)

    print(f"✅ Model assets successfully cached in {cache_dir}")


if __name__ == "__main__":
    download_foundation_model()
