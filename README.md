# OmniMatch CV: Universal Object Detection via Visual Search

OmniMatch CV is a flexible computer vision framework designed for high-precision object localization without the need for task-specific model retraining. By combining Foundation Models (DINOv3) with Vector Search (FAISS), the system enables users to locate anomalies or specific features across high-resolution imagery through a simple "Reference-to-Inference" workflow.

## Core Features

* **Foundation Model Backbone**: Utilizes DINOv3 (Vision Transformer) for robust, scale-invariant feature extraction.
* **Vector Retrieval Engine**: Employs FAISS (Facebook AI Similarity Search) for sub-millisecond similarity matching against a target gallery.
* **Interactive Target Calibration**: A dual-page Streamlit interface allowing users to visually measure target structures and dynamically update pipeline parameters.
* **Production Pipeline**: Features a FastAPI backend with GPU acceleration support, sliding window processing, and Non-Maximum Suppression (NMS).
* **Structured Artifact Logging**: Automatic generation of annotated result images and JSONL metadata for downstream data analysis.

---

## Technical Architecture

The system operates on a retrieval-based detection logic rather than traditional classification:

1. **Indexing Phase**: Reference patches (the "target" objects) are embedded into a high-dimensional vector space and stored in a FAISS index.
2. **Calibration Phase**: The user defines the search window size and stride through the UI. The UI maps browser-side coordinates to original high-resolution image pixels.
3. **Inference Phase**:
* The input image is processed via a sliding window.
* Crops are upscaled to the model's native resolution ().
* Batched embeddings are queried against the FAISS index.
* Detections above the similarity threshold are filtered via NMS to remove redundancies.



---

## Directory Structure

```text
.
├── app/
│   ├── pages/              # Multipage UI: config_page.py & run_page.py
│   ├── api.py              # FastAPI backend entry point
│   ├── config.yaml         # Centralized configuration (paths, model, detection)
│   ├── main_ui.py          # Streamlit entry point & navigation
│   └── pipeline.py         # Sliding window & NMS logic
├── data/
│   ├── indexes/            # FAISS .index and metadata.json
│   ├── results/            # Annotated PNGs and JSONL logs
│   ├── tests/              # High-resolution source images
│   └── train/              # Reference gallery patches (e.g., craters)
├── models/                 # Local cache for DINOv3 model weights
├── src/
│   ├── build_index.py      # Script to generate the vector index
│   ├── embedder.py         # PyTorch DINOv3 implementation
│   ├── img_preprocessing.py # CLAHE and normalization logic
│   └── model_downloader.py # Utility to pre-fetch weights
├── .gitignore              # Version control exclusions
├── README.md               # Project documentation
└── requirements.txt        # Python dependencies

```

---

## Installation and Usage

### Prerequisites

* Python 3.10+
* NVIDIA GPU with CUDA 11.8+ (Recommended)

### Setup

1. Clone the repository and install dependencies:

```bash
pip install -r requirements.txt

```

2. Build the vector index:

```bash
export PYTHONPATH=$PYTHONPATH:.
python src/build_index.py

```

3. Launch the services:

```bash
# Start the FastAPI backend
uvicorn app.api:app --host 0.0.0.0 --port 8000

# In a new terminal, start the UI
streamlit run app/main_ui.py

```

---

## Use Cases Demonstrated

The architecture is domain-agnostic and directly applicable to:

* **Industrial Quality Control**: Identifying surface defects in manufacturing.
* **Satellite Imagery**: Locating specific vessel types or infrastructure.
* **Biomedical Imaging**: Detecting specific cellular structures in pathology slides.

---

## License

This project is licensed under the MIT License.

---