import io
import yaml
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from contextlib import asynccontextmanager

from src.embedder import ProductionEmbedder
from app.pipeline import DetectionPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages the lifecycle of the application, loading the model and
    index only once at startup.
    """
    # 1. Load configuration
    try:
        config_path = "app/config.yaml"
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        raise RuntimeError("Config file 'app/config.yaml' not found.")

    # 2. Initialize high-performance components
    model_name = cfg["model"]["name"]
    cache_dir = cfg["model"]["cache_dir"]

    # Store embedder and pipeline in app.state
    embedder = ProductionEmbedder(model_name, cache_dir)
    pipeline = DetectionPipeline(config_path, embedder)

    # Load the pre-built search index
    pipeline.load_index()

    # Attach to state for global accessibility
    app.state.pipeline = pipeline

    print("🚀 OmniMatch CV is ready: Model and Index loaded.")
    yield

    # 3. Cleanup logic
    print("🛑 Shutting down: Cleaning up resources.")
    del app.state.pipeline


app = FastAPI(
    title="OmniMatch CV API",
    description="Universal Visual Search and Detection Engine",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/detect")
async def detect_objects(request: Request, file: UploadFile = File(...)):
    """
    Receives an image and returns detected object coordinates and confidence.
    """
    # Validate MIME type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        # Read file using memory-efficient spooled temporary file logic
        content = await file.read()
        img = Image.open(io.BytesIO(content)).convert("RGB")

        # Access pipeline from app state
        pipeline = request.app.state.pipeline

        # Execute detection (Batched Inference + NMS)
        detections = pipeline.detect_from_pil(img)

        # Format standardized JSON response
        results = [
            {
                "box": {"x1": d[0], "y1": d[1], "x2": d[2], "y2": d[3]},
                "score": round(float(d[4]), 4),
            }
            for d in detections
        ]

        return {"filename": file.filename, "count": len(results), "detections": results}

    except Exception as e:
        # Structured logging or generic error response
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Simple endpoint to verify the service is running."""
    return {"status": "healthy"}
