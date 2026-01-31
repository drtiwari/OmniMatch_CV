import io
import yaml
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Request, Query
from contextlib import asynccontextmanager

from src.embedder import ProductionEmbedder
from app.pipeline import DetectionPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes heavy resources once at startup."""
    try:
        config_path = "app/config.yaml"
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        model_name = config["model"]["name"]
        cache_dir = config["model"]["cache_dir"]

        # Initialize and store in app.state
        embedder = ProductionEmbedder(model_name, cache_dir)
        pipeline = DetectionPipeline(config_path, embedder)
        pipeline.load_index()

        app.state.pipeline = pipeline
        app.state.default_config = config

        print("OmniMatch CV API: Resources Loaded Successfully")
        yield
    finally:
        print("OmniMatch CV API: Cleaning up")


app = FastAPI(title="OmniMatch CV API", lifespan=lifespan)


@app.post("/detect")
async def detect_objects(
    request: Request,
    file: UploadFile = File(...),
    # Optional query parameters to override YAML defaults
    size: int = Query(None),
    stride: int = Query(None),
    threshold: float = Query(None),
):
    """
    Receives an image and optional overrides for size, stride, and threshold.
    """
    allowed_types = {"image/jpeg", "image/png", "image/gif"}
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="Unsupported image type.")

    try:
        # 1. Load Image
        content = await file.read()
        img = Image.open(io.BytesIO(content)).convert("RGB")

        # 2. Get Pipeline from State
        pipeline = request.app.state.pipeline

        # 3. Apply Dynamic Overrides if provided by UI
        original_size = pipeline.cfg_detection["size"]
        original_stride = pipeline.cfg_detection["stride"]
        original_threshold = pipeline.cfg_detection["threshold"]

        if size:
            pipeline.cfg_detection["size"] = size
        if stride:
            pipeline.cfg_detection["stride"] = stride
        if threshold:
            pipeline.cfg_detection["threshold"] = threshold

        # 4. Execute Detection
        detections = pipeline.detect_from_pil(img)

        # 5. Restore Original Config (to keep the API thread-safe)
        pipeline.cfg_detection["size"] = original_size
        pipeline.cfg_detection["stride"] = original_stride
        pipeline.cfg_detection["threshold"] = original_threshold

        # 6. Format Response
        results = [
            {
                "box": {"x1": d[0], "y1": d[1], "x2": d[2], "y2": d[3]},
                "score": round(float(d[4]), 4),
            }
            for d in detections
        ]

        return {"filename": file.filename, "count": len(results), "detections": results}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
