import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="GrumpifyCat")
weights = {"AtoB": "G_AB.pth", "BtoA": "G_BA.pth"}


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/preview.jpg")
def preview():
    return FileResponse(ROOT / "preview.jpg")


@lru_cache(maxsize=2)
def load_generator(path):
    import torch
    from model import Generator

    net = Generator()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


@app.post("/translate")
def translate(image: UploadFile, direction: Literal["AtoB", "BtoA"] = Form(...)):
    raw = image.file.read(8 * 1024**2 + 1)
    if len(raw) > 8 * 1024**2:
        raise HTTPException(413, "Choose an image under 8 MB.")
    try:
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as src:
            if src.width * src.height > 16000000:
                raise HTTPException(413, "Maximum image size is 16 megapixels.")
            rgb = ImageOps.exif_transpose(src).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Choose a valid JPEG, PNG or WebP.")
    path = ROOT / "weights" / weights[direction]
    if not path.is_file():
        raise HTTPException(503, f"Install weights/{path.name} from the evaluation export to enable translation.")
    import torch
    from torchvision.transforms.functional import to_tensor, to_pil_image
    net = load_generator(path)
    x = to_tensor(rgb.resize((128, 128), Image.Resampling.BILINEAR))
    with torch.inference_mode():
        pred = net((2*x-1).unsqueeze(0))[0]
    buf = BytesIO()
    to_pil_image(((pred+1)/2).clamp(0, 1)).save(buf, format="PNG")
    return {"generated_image": base64.b64encode(buf.getvalue()).decode(),
            "metadata": {"direction": direction, "model": "CycleGAN", "size": [128, 128], "format": "PNG"}}
