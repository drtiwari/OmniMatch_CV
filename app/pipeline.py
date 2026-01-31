# app.pipeline.py
import os
import faiss
import yaml
import json
import numpy as np
from PIL import Image
from src.img_preprocessing import preprocess


class DetectionPipeline:
    def __init__(self, config_path, embedder):
        """
        Initializes the pipeline by reading the nested config.yaml.
        """
        with open(config_path, "r") as f:
            full_cfg = yaml.safe_load(f)

        # Extract specific subsections for easier access
        self.cfg_model = full_cfg["model"]
        self.cfg_detection = full_cfg["detection"]
        self.cfg_paths = full_cfg["paths"]
        self.embedder = embedder
        self.index = None
        self.metadata = None

    def load_index(self):
        """Loads FAISS index and metadata from the flattened index_dir."""
        index_path = os.path.join(self.cfg_paths["index_dir"], "gallery.index")
        meta_path = os.path.join(self.cfg_paths["index_dir"], "metadata.json")

        if not os.path.exists(index_path) or not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Index files not found in {self.cfg_paths['index_dir']}"
            )

        self.index = faiss.read_index(index_path)
        with open(meta_path, "r") as f:
            self.metadata = json.load(f)
        print(f"Pipeline: Loaded index with {self.index.ntotal} vectors.")

    def _nms(self, detections, iou_threshold):
        """
        Vectorized Non-Maximum Suppression to clean up overlapping boxes.
        """
        if len(detections) == 0:
            return []

        boxes = np.array([d[:4] for d in detections])
        scores = np.array([d[4] for d in detections])

        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(detections[i])

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        return keep

    def detect_from_pil(self, img: Image.Image):
        W, H = img.size
        size = self.cfg_detection["size"]
        stride = self.cfg_detection["stride"]
        batch_size = self.cfg_model["batch_size"]

        # Calculate steps correctly to include the edge case where W/H == size
        x_end = max(1, W - size + 1)
        y_end = max(1, H - size + 1)

        all_raw_hits = []
        batch_images, batch_coords = [], []

        print(f"DEBUG: Image {W}x{H}, Window {size}, Stride {stride}")

        for y in range(0, y_end, stride):
            for x in range(0, x_end, stride):
                # Ensure we don't exceed image boundaries
                curr_x = min(x, W - size)
                curr_y = min(y, H - size)

                crop = img.crop((curr_x, curr_y, curr_x + size, curr_y + size))

                # Upscale to 224 for DINOv3 features
                if size != 224:
                    crop = crop.resize(
                        (224, 224), Image.Resampling.NEAREST
                    )  # BICUBIC, BILINEAR

                # Preprocess (Ensure this matches build_index.py exactly)
                # batch_images.append(preprocess(crop))
                batch_images.append(crop)
                batch_coords.append((curr_x, curr_y))

                if len(batch_images) == batch_size:
                    self._process_batch(batch_images, batch_coords, all_raw_hits)
                    batch_images, batch_coords = [], []

        # Process remaining windows in the final batch
        if batch_images:
            self._process_batch(batch_images, batch_coords, all_raw_hits)

        return self._nms(all_raw_hits, self.cfg_detection["iou_threshold"])

    def _process_batch(self, images, coords, hit_list):
        """
        Performs GPU-accelerated embedding and FAISS search.
        """
        embeddings = self.embedder.embed_batch(images)
        # top-1 similarity search
        D, I = self.index.search(embeddings, 1)

        print(f"DEBUG: Max Similarity Score found: {np.max(D)}")

        threshold = self.cfg_detection["threshold"]
        size = self.cfg_detection["size"]

        for idx, score in enumerate(D):
            if score[0] > threshold:
                x, y = coords[idx]
                hit_list.append((x, y, x + size, y + size, float(score[0])))
