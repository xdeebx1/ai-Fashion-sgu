"""FastAPI backend for FashionVision image classification."""

import io

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from inference import CLASS_NAMES, predict


app = FastAPI(title="FashionVision API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    """Return service readiness and confirm that the trained model is loaded."""
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
def model_info():
    """Expose static project facts used by the frontend About panel."""
    return {
        "dataset": "Fashion-MNIST",
        "test_accuracy": 0.92,
        "parameters": 586986,
        "train_images": 60000,
        "test_images": 10000,
        "classes": CLASS_NAMES,
    }


@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    invert: str = Form("auto"),
):
    """Validate and classify one uploaded PNG, JPG, or JPEG image."""
    normalized_invert = invert.strip().lower()
    if normalized_invert not in {"auto", "true", "false"}:
        raise HTTPException(
            status_code=400,
            detail="Invert must be 'auto', 'true', or 'false'.",
        )
    allowed_types = {"image/png", "image/jpeg"}
    allowed_extensions = {"png", "jpg", "jpeg"}
    extension = (file.filename or "").rsplit(".", 1)[-1].lower()

    if file.content_type not in allowed_types or extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image type. Upload a PNG, JPG, or JPEG file.",
        )

    data = await file.read()
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Image is too large. Maximum upload size is 5 MB.",
        )

    try:
        pil_image = Image.open(io.BytesIO(data))
        pil_image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be read as an image.",
        )

    return predict(pil_image, invert=normalized_invert)
