# src/embedder.py
import torch
import numpy as np
from transformers import AutoImageProcessor, AutoModel


class ProductionEmbedder:
    def __init__(self, model_name, cache_dir):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(
            model_name, cache_dir=cache_dir
        )
        self.model = AutoModel.from_pretrained(model_name, cache_dir=cache_dir).to(
            self.device
        )
        self.model.eval()

    @torch.no_grad()
    def embed_batch(self, images):
        """
        Processes a list of PIL images in a single GPU batch.
        """
        if not images:
            return np.array([]).reshape(0, 0)

        # Processor handles resizing and normalization into (Batch, C, H, W)
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)

        # Use the CLS token (index 0) as the global image embedding
        embeddings = outputs.last_hidden_state[:, 0]

        # L2 Normalization for cosine similarity search in FAISS
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy().astype("float32")
