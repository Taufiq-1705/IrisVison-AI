"""AI Sentinel (Iris Vision) - Standalone Single-File FastAPI Server for Railway Deployment.

Loads both Layer-1 Binary Gatekeeper and Layer-2 5-Class Ocular Disease Classifier
from a single combined checkpoint (`ai_sentinel_bundle.pth`) with zero dependency
on training/research modules (`pandas`, `scikit-learn`, `matplotlib`, `seaborn`).

Environment Variables (Railway-compatible):
- PORT        : HTTP port injected by Railway (default: 8000)
- BUNDLE_PATH : Path to `ai_sentinel_bundle.pth` (default: ./ai_sentinel_bundle.pth)
- BUNDLE_URL  : Optional direct download URL if `ai_sentinel_bundle.pth` is not in container
- TORCH_NUM_THREADS : CPU thread cap for container inference (default: 2)
"""

import base64
from contextlib import asynccontextmanager
import hashlib
import io
import os
from pathlib import Path
import platform
import time
from typing import Dict, Optional, Set, Tuple
import urllib.request

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
import numpy as np
from PIL import Image, ImageFile, ImageOps
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

# Enforce strict decoding so truncated image streams raise an error
ImageFile.LOAD_TRUNCATED_IMAGES = False

# Cap CPU thread oversubscription in cloud containers unless overridden
torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "2")))

# ==============================================================================
# Core Constants & Thresholds
# ==============================================================================
APP_DIR = Path(__file__).resolve().parent
DEFAULT_BUNDLE_CANDIDATES = [
    Path(os.getenv("BUNDLE_PATH", str(APP_DIR / "ai_sentinel_bundle.pth"))),
    APP_DIR.parent / "models" / "ai_sentinel_bundle.pth",
]

CLASSES: list[str] = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
CLASSES_5: list[str] = ["cataract", "diabetic_retinopathy", "glaucoma", "non_fundus", "normal"]
OOD_CLASS_NAME: str = "non_fundus"

IMAGE_SIZE: Tuple[int, int] = (224, 224)
MIN_IMAGE_DIMENSION: int = 224
ALLOWED_API_FORMATS: Set[str] = {"JPEG", "PNG"}

CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)
FUNDUS_BORDER_RATIO: float = 0.05
FUNDUS_BORDER_BRIGHTNESS_THRESHOLD: float = 25.0
FUNDUS_ROI_THRESHOLD: int = 12
MIN_ROI_AREA_RATIO: float = 0.20
BLUR_LAPLACIAN_THRESHOLD: float = 100.0

IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]

CONFIDENCE_THRESHOLD: float = 0.90
GATEKEEPER_EYE_THRESHOLD: float = 0.65
L2_NON_FUNDUS_THRESHOLD: float = 0.40

FORMAT_TO_EXTENSIONS: dict[str, set[str]] = {
    "JPEG": {".jpg", ".jpeg"},
    "PNG": {".png"},
    "WEBP": {".webp"},
    "BMP": {".bmp"},
}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# Domain Image Validation & EXIF Stripping (FundusImage)
# ==============================================================================
class ImageValidationError(ValueError):
    """Raised when an uploaded ocular image fails format, magic-byte, integrity, or resolution checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def detect_magic_format(data: bytes) -> str:
    """Detect true image container format strictly from magic-byte signatures."""
    if not data or len(data) < 4:
        return "UNKNOWN"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if data.startswith(b"BM"):
        return "BMP"
    return "UNKNOWN"


class FundusImage:
    """Represents and validates an ocular fundus image in memory."""

    def __init__(self, raw_bytes: bytes, filename: Optional[str] = None) -> None:
        self.raw_bytes: bytes = raw_bytes if raw_bytes is not None else b""
        self.filename: Optional[str] = filename
        self.format: str = detect_magic_format(self.raw_bytes)
        self.lebarPx: int = 0
        self.tinggiPx: int = 0
        self.channels: int = 0
        self.sha256: str = self.computeHash() if self.raw_bytes else ""
        self._decoded_raw: Optional[np.ndarray] = None

        if self.format != "UNKNOWN":
            self._try_inspect_dimensions()

    def _try_inspect_dimensions(self) -> None:
        try:
            nparr = np.frombuffer(self.raw_bytes, np.uint8)
            arr = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            if arr is not None and arr.size > 0:
                h, w = arr.shape[:2]
                ch = 1 if arr.ndim == 2 else int(arr.shape[2])
                self.tinggiPx = int(h)
                self.lebarPx = int(w)
                self.channels = ch
                self._decoded_raw = arr
        except Exception:
            pass

    def computeHash(self) -> str:
        if not self.raw_bytes:
            self.sha256 = ""
            return ""
        self.sha256 = hashlib.sha256(self.raw_bytes).hexdigest()
        return self.sha256

    def validateFormat(
        self,
        allowed_formats: Optional[Set[str]] = None,
        min_width: int = MIN_IMAGE_DIMENSION,
        min_height: int = MIN_IMAGE_DIMENSION,
        check_extension: bool = True,
    ) -> bool:
        allowed_formats = (
            set(ALLOWED_API_FORMATS)
            if allowed_formats is None
            else {f.upper() for f in allowed_formats}
        )

        if not self.raw_bytes:
            raise ImageValidationError("Uploaded file is empty (0 bytes).", status_code=400)

        if check_extension and self.filename:
            ext = Path(self.filename).suffix.lower()
            allowed_exts: set[str] = set()
            for fmt in allowed_formats:
                allowed_exts.update(FORMAT_TO_EXTENSIONS.get(fmt, set()))
            if ext and ext not in allowed_exts:
                raise ImageValidationError(
                    f"Unsupported file extension '{ext}'. Allowed formats: {sorted(allowed_formats)} "
                    f"({sorted(allowed_exts)}).",
                    status_code=400,
                )

        if self.format not in allowed_formats:
            raise ImageValidationError(
                f"Invalid or spoofed image format (detected magic bytes: '{self.format}'). "
                f"Allowed formats: {sorted(allowed_formats)}.",
                status_code=400,
            )

        if check_extension and self.filename:
            ext = Path(self.filename).suffix.lower()
            expected_exts = FORMAT_TO_EXTENSIONS.get(self.format, set())
            if ext and expected_exts and ext not in expected_exts:
                raise ImageValidationError(
                    f"File extension '{ext}' does not match actual magic-byte format '{self.format}'.",
                    status_code=400,
                )

        if self.format == "JPEG":
            trimmed = self.raw_bytes.rstrip(b"\x00\r\n\t ")
            if not trimmed.endswith(b"\xff\xd9"):
                raise ImageValidationError(
                    "Truncated or incomplete JPEG byte stream (missing EOI marker).",
                    status_code=400,
                )

        try:
            ImageFile.LOAD_TRUNCATED_IMAGES = False
            with Image.open(io.BytesIO(self.raw_bytes)) as pil_check:
                pil_check.verify()
            with Image.open(io.BytesIO(self.raw_bytes)) as pil_load:
                pil_load.load()
        except Exception as exc:
            raise ImageValidationError(
                f"Corrupt or truncated image data: {exc}",
                status_code=400,
            ) from exc

        if self._decoded_raw is None:
            self._try_inspect_dimensions()
        if self._decoded_raw is None or self.lebarPx <= 0 or self.tinggiPx <= 0:
            raise ImageValidationError("Unable to decode image pixel array.", status_code=400)

        if self.lebarPx < min_width or self.tinggiPx < min_height:
            raise ImageValidationError(
                f"Image resolution {self.lebarPx}x{self.tinggiPx}px is below the minimum "
                f"required resolution of {min_width}x{min_height}px.",
                status_code=400,
            )

        return True

    def has_exif(self) -> bool:
        try:
            with Image.open(io.BytesIO(self.raw_bytes)) as img:
                exif = img.getexif()
                if exif and len(exif) > 0:
                    return True
                if img.info.get("exif"):
                    return True
        except Exception:
            pass
        return False

    def stripExif(self, jpeg_quality: int = 95) -> bytes:
        if not self.raw_bytes or self.format == "UNKNOWN":
            raise ImageValidationError("Cannot strip EXIF from invalid or empty image bytes.")

        with Image.open(io.BytesIO(self.raw_bytes)) as img:
            img_oriented = ImageOps.exif_transpose(img)
            clean_img = Image.fromarray(np.asarray(img_oriented))

            buf = io.BytesIO()
            save_fmt = self.format if self.format in {"JPEG", "PNG", "WEBP", "BMP"} else "PNG"
            if save_fmt == "JPEG":
                if clean_img.mode not in ("RGB", "L"):
                    clean_img = clean_img.convert("RGB")
                clean_img.save(buf, format="JPEG", quality=jpeg_quality)
            else:
                clean_img.save(buf, format=save_fmt)

        self.raw_bytes = buf.getvalue()
        self.computeHash()
        self._try_inspect_dimensions()
        return self.raw_bytes

    def to_bgr_array(self) -> np.ndarray:
        if self._decoded_raw is None:
            self._try_inspect_dimensions()
        if self._decoded_raw is None:
            raise ImageValidationError("Image cannot be decoded to BGR array.")

        arr = self._decoded_raw
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        if arr.shape[2] == 3:
            return arr.copy()
        raise ImageValidationError(f"Unsupported channel count: {arr.shape}")


# ==============================================================================
# Preprocessing (ROI Crop + Resize 224x224 + LAB CLAHE)
# ==============================================================================
def compute_border_brightness(
    img: np.ndarray,
    border_ratio: float = FUNDUS_BORDER_RATIO,
) -> float:
    if img is None or img.size == 0:
        return 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]
    bh = max(1, int(round(h * border_ratio)))
    bw = max(1, int(round(w * border_ratio)))

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bh, :] = True
    border_mask[-bh:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    return float(gray[border_mask].mean())


def safe_crop_fundus_roi(
    img: np.ndarray,
    border_ratio: float = FUNDUS_BORDER_RATIO,
    border_brightness_threshold: float = FUNDUS_BORDER_BRIGHTNESS_THRESHOLD,
    roi_threshold: int = FUNDUS_ROI_THRESHOLD,
    min_roi_area_ratio: float = MIN_ROI_AREA_RATIO,
    padding: int = 2,
) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Input image is empty or None.")

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    if compute_border_brightness(img, border_ratio=border_ratio) > border_brightness_threshold:
        return img.copy()

    h, w = img.shape[:2]
    max_channel = np.max(img, axis=2)
    blurred = cv2.GaussianBlur(max_channel, (5, 5), 0)
    mask = (blurred > roi_threshold).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img.copy()

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest_contour)
    if bw < 32 or bh < 32 or ((bw * bh) / float(h * w)) < min_roi_area_ratio:
        return img.copy()

    x1, y1 = max(0, x - padding), max(0, y - padding)
    x2, y2 = min(w, x + bw + padding), min(h, y + bh + padding)
    return img[y1:y2, x1:x2].copy()


def apply_clahe_lab(
    img_bgr: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge((l_enhanced, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def preprocess_image(
    img_bgr: np.ndarray,
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    cropped = safe_crop_fundus_roi(img_bgr)
    h, w = cropped.shape[:2]
    interp = cv2.INTER_AREA if (h > target_size[1] or w > target_size[0]) else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, target_size, interpolation=interp)
    enhanced_bgr = apply_clahe_lab(resized)
    return cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)


# ==============================================================================
# Model Architecture & Grad-CAM
# ==============================================================================
class EyeDiseaseClassifier(nn.Module):
    """Multi-class (2, 4, or 5-class) ocular classifier with custom regularized head."""

    def __init__(self, backbone_name: str = "mobilenet_v2", num_classes: int = 5) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower().strip()
        self.num_classes = num_classes

        if self.backbone_name == "mobilenet_v2":
            base_model = models.mobilenet_v2(weights=None)
            self.features = base_model.features
            in_features = base_model.classifier[1].in_features
        elif self.backbone_name == "mobilenet_v3_small":
            base_model = models.mobilenet_v3_small(weights=None)
            self.features = base_model.features
            in_features = base_model.classifier[0].in_features
        elif self.backbone_name == "efficientnet_b0":
            base_model = models.efficientnet_b0(weights=None)
            self.features = base_model.features
            in_features = base_model.classifier[1].in_features
        elif self.backbone_name == "resnet50":
            base_model = models.resnet50(weights=None)
            self.features = nn.Sequential(
                base_model.conv1,
                base_model.bn1,
                base_model.relu,
                base_model.maxpool,
                base_model.layer1,
                base_model.layer2,
                base_model.layer3,
                base_model.layer4,
            )
            in_features = base_model.fc.in_features
        else:
            raise ValueError(f"Unsupported backbone '{backbone_name}'.")

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(p=0.35),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(p=0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.head(x)

    def get_target_layer_for_cam(self) -> nn.Module:
        return self.features[-1]


class GradCAM:
    """Native PyTorch Grad-CAM extractor."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output: torch.Tensor) -> None:
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad

    def generate(
        self, input_tensor: torch.Tensor, class_idx: Optional[int] = None
    ) -> Tuple[np.ndarray, int, float]:
        self.model.eval()
        self.activations = None
        self.gradients = None

        input_tensor = input_tensor.requires_grad_(True)
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)

        pred_idx = int(torch.argmax(probs, dim=1).item())
        pred_conf = float(probs[0, pred_idx].item())
        target_cls = pred_idx if class_idx is None else int(class_idx)

        self.model.zero_grad(set_to_none=True)
        logits[0, target_cls].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = F.relu(torch.sum(weights * self.activations, dim=1).squeeze(0))

        cam_np = cam.detach().cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        cam_np = (
            (cam_np - cam_min) / (cam_max - cam_min)
            if (cam_max - cam_min) > 1e-8
            else np.zeros_like(cam_np)
        )

        cam_resized = cv2.resize(cam_np, IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)
        return np.clip(cam_resized, 0.0, 1.0), pred_idx, pred_conf

    def close(self) -> None:
        self._forward_handle.remove()


# ==============================================================================
# Bundle Resolution & Application Lifespan
# ==============================================================================
app_state: dict = {
    "bundle_path": None,
    "model": None,
    "model_classes": CLASSES_5,
    "backbone": "mobilenet_v2",
    "gatekeeper_model": None,
    "device": None,
    "cam_extractor": None,
    "transform": None,
}


def resolve_bundle_path() -> Optional[Path]:
    """Locate `ai_sentinel_bundle.pth` locally or download it from `BUNDLE_URL` if configured."""
    for candidate in DEFAULT_BUNDLE_CANDIDATES:
        if candidate.exists():
            return candidate

    bundle_url = os.getenv("BUNDLE_URL", "").strip()
    if bundle_url:
        target = DEFAULT_BUNDLE_CANDIDATES[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Downloading model bundle from BUNDLE_URL -> {target} ...")
        urllib.request.urlretrieve(bundle_url, str(target))
        if target.exists() and target.stat().st_size > 0:
            return target
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both Gatekeeper and 5-Class models from a single `ai_sentinel_bundle.pth`."""
    device = get_device()
    app_state["device"] = device
    app_state["transform"] = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    bundle_path = resolve_bundle_path()
    if bundle_path is None:
        print(
            "[WARN] Bundle checkpoint 'ai_sentinel_bundle.pth' not found and BUNDLE_URL is unset. "
            "Starting in degraded mode."
        )
    else:
        bundle = torch.load(bundle_path, map_location=device, weights_only=False)
        app_state["bundle_path"] = bundle_path

        # 1. Load Layer-1 Gatekeeper from bundle
        if "gatekeeper" in bundle:
            gk_info = bundle["gatekeeper"]
            gk_model = EyeDiseaseClassifier(
                backbone_name=gk_info.get("backbone_name", "mobilenet_v2"),
                num_classes=int(gk_info.get("num_classes", 2)),
            )
            gk_model.load_state_dict(gk_info["model_state_dict"])
            gk_model.to(device).eval()
            app_state["gatekeeper_model"] = gk_model

        # 2. Load Layer-2 Main 5-Class Classifier from bundle
        main_info = bundle["main_model"]
        backbone = main_info.get("backbone_name", "mobilenet_v2")
        num_classes = int(main_info.get("num_classes", 5))
        model_classes = list(main_info.get("classes", CLASSES_5))

        main_model = EyeDiseaseClassifier(backbone_name=backbone, num_classes=num_classes)
        main_model.load_state_dict(main_info["model_state_dict"])
        main_model.to(device).eval()

        app_state["model"] = main_model
        app_state["backbone"] = backbone
        app_state["model_classes"] = model_classes
        app_state["cam_extractor"] = GradCAM(main_model, main_model.get_target_layer_for_cam())

        # Warm-up pass
        dummy = torch.zeros((1, 3, *IMAGE_SIZE), device=device)
        with torch.no_grad():
            if app_state["gatekeeper_model"] is not None:
                app_state["gatekeeper_model"](dummy)
            main_model(dummy)

        print(
            f"[INFO] Loaded Bundle: {bundle_path.name} on {device} | "
            f"Backbone={backbone} | Gatekeeper={'ON' if app_state['gatekeeper_model'] else 'OFF'}"
        )

    yield

    if app_state["cam_extractor"] is not None:
        app_state["cam_extractor"].close()
    print("[INFO] AI Sentinel Standalone API Shutdown Cleanly.")


app = FastAPI(
    title="AI Sentinel - Iris Vision API (Standalone Bundle)",
    description=(
        "Standalone Railway deployment of Iris Vision with 2-Layer Defense-in-Depth "
        "OOD Rejection & Grad-CAM Explainability loaded from a single .pth bundle."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# Pydantic Schemas
# ==============================================================================
class HealthResponse(BaseModel):
    status: str = Field(..., examples=["healthy"])
    model_name: str = Field(..., examples=["ai_sentinel_bundle.pth"])
    backbone: str = Field(..., examples=["mobilenet_v2"])
    device: str = Field(..., examples=["cpu"])
    gpu_name: Optional[str] = Field(None)
    gpu_memory_allocated_mb: Optional[float] = Field(None)
    model_loaded: bool = Field(..., examples=[True])
    gatekeeper_loaded: bool = Field(default=False, examples=[True])
    ood_defense_enabled: bool = Field(default=False, examples=[True])
    gatekeeper_threshold: float = Field(default=GATEKEEPER_EYE_THRESHOLD, examples=[0.65])
    l2_non_fundus_threshold: float = Field(default=L2_NON_FUNDUS_THRESHOLD, examples=[0.40])
    confidence_threshold: float = Field(..., examples=[0.90])
    classes: list[str] = Field(..., examples=[CLASSES])
    model_classes: list[str] = Field(default_factory=lambda: CLASSES_5)
    version: str = Field(..., examples=["2.0.0"])


class BlurAssessment(BaseModel):
    laplacian_variance: float = Field(..., examples=[215.4])
    is_blurry: bool = Field(..., examples=[False])
    threshold: float = Field(..., examples=[100.0])
    warning: Optional[str] = Field(None)


class PredictionResponse(BaseModel):
    status: str = Field(default="success")
    filename: str = Field(..., examples=["104.jpg"])
    predicted_class: str = Field(..., examples=["cataract"])
    confidence: float = Field(..., examples=[0.9842])
    confidence_percentage: str = Field(..., examples=["98.42%"])
    confidence_threshold: float = Field(..., examples=[0.90])
    is_confident: bool = Field(..., examples=[True])
    diagnosis_status: str = Field(..., examples=["confident"])
    gatekeeper_eye_score: Optional[float] = Field(None)
    non_fundus_score: Optional[float] = Field(None)
    blur_assessment: BlurAssessment
    probabilities: Dict[str, float]
    gradcam_base64: str
    inference_time_ms: float
    clinical_notes: Optional[str] = Field(None)


# ==============================================================================
# Helpers & Endpoints
# ==============================================================================
def validate_and_decode_image(file: UploadFile, file_bytes: bytes) -> np.ndarray:
    fundus_img = FundusImage(file_bytes, filename=file.filename)
    try:
        fundus_img.validateFormat(
            allowed_formats=ALLOWED_API_FORMATS,
            min_width=MIN_IMAGE_DIMENSION,
            min_height=MIN_IMAGE_DIMENSION,
            check_extension=True,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    if file.content_type and not (
        file.content_type.startswith("image/")
        or file.content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid content type '{file.content_type}'. Expected an image file.",
        )

    if fundus_img.has_exif():
        fundus_img.stripExif()

    return fundus_img.to_bgr_array()


def assess_image_blur(img_bgr: np.ndarray) -> BlurAssessment:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    is_blurry = bool(lap_var < BLUR_LAPLACIAN_THRESHOLD)
    warning = (
        f"Image sharpness is low (Laplacian variance {lap_var:.1f} < {BLUR_LAPLACIAN_THRESHOLD:.1f}). "
        "Consider capturing a sharper photo for higher diagnostic reliability."
        if is_blurry
        else None
    )
    return BlurAssessment(
        laplacian_variance=lap_var,
        is_blurry=is_blurry,
        threshold=BLUR_LAPLACIAN_THRESHOLD,
        warning=warning,
    )


def generate_gradcam_base64(prep_rgb: np.ndarray, target_class_idx: int) -> str:
    cam_extractor = app_state["cam_extractor"]
    device = app_state["device"]
    transform = app_state["transform"]

    input_tensor = transform(Image.fromarray(prep_rgb)).unsqueeze(0).to(device)
    cam_map, _, _ = cam_extractor.generate(input_tensor, class_idx=target_class_idx)

    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_map), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay_rgb = np.clip(
        0.58 * prep_rgb.astype(np.float32) + 0.42 * heatmap_rgb.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)

    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    success, encoded_jpg = cv2.imencode(
        ".jpg", overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to encode Grad-CAM heatmap image.",
        )
    return "data:image/jpeg;base64," + base64.b64encode(encoded_jpg.tobytes()).decode("utf-8")


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    device = app_state["device"]
    is_cuda = (device is not None) and (device.type == "cuda")
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else None
    mem_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2) if is_cuda else None
    bundle_path = app_state.get("bundle_path")
    model_classes = app_state.get("model_classes", CLASSES_5)
    gk_loaded = app_state.get("gatekeeper_model") is not None
    ood_enabled = gk_loaded or (OOD_CLASS_NAME in model_classes)

    return HealthResponse(
        status="healthy" if app_state["model"] is not None else "degraded",
        model_name=bundle_path.name if bundle_path else "ai_sentinel_bundle.pth",
        backbone=app_state.get("backbone", "mobilenet_v2"),
        device=str(device) if device else "unknown",
        gpu_name=gpu_name,
        gpu_memory_allocated_mb=mem_mb,
        model_loaded=app_state["model"] is not None,
        gatekeeper_loaded=gk_loaded,
        ood_defense_enabled=ood_enabled,
        gatekeeper_threshold=GATEKEEPER_EYE_THRESHOLD,
        l2_non_fundus_threshold=L2_NON_FUNDUS_THRESHOLD,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        classes=CLASSES,
        model_classes=model_classes,
        version="2.0.0",
    )


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict_ocular_disease(
    file: UploadFile = File(..., description="Retinal fundus image file (JPG, PNG)"),
):
    model = app_state["model"]
    gk_model = app_state.get("gatekeeper_model")
    model_classes: list[str] = app_state.get("model_classes", CLASSES_5)
    device = app_state["device"]
    transform = app_state["transform"]

    if model is None or app_state["cam_extractor"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model bundle is not loaded on server.",
        )

    t0 = time.time()
    file_bytes = await file.read()
    img_bgr = validate_and_decode_image(file, file_bytes)

    blur_assessment = assess_image_blur(img_bgr)
    prep_rgb = preprocess_image(img_bgr, target_size=IMAGE_SIZE)
    input_tensor = transform(Image.fromarray(prep_rgb)).unsqueeze(0).to(device)
    use_amp = device.type == "cuda"

    # Layer 1: Binary Gatekeeper Check
    gatekeeper_eye_score: Optional[float] = None
    if gk_model is not None:
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp):
                gk_logits = gk_model(input_tensor)
                gk_probs = F.softmax(gk_logits, dim=1).squeeze(0)
        gatekeeper_eye_score = round(float(gk_probs[1].item()), 4)

        if gatekeeper_eye_score < GATEKEEPER_EYE_THRESHOLD:
            elapsed_ms = round((time.time() - t0) * 1000.0, 2)
            msg = "Gambar ditolak oleh Gatekeeper: Citra yang diunggah bukan foto fundus retina."
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                content={
                    "status": "rejected_ood",
                    "rejected_by": "layer1_gatekeeper",
                    "filename": file.filename or "uploaded_image",
                    "detail": msg,
                    "message": msg,
                    "gatekeeper_eye_score": gatekeeper_eye_score,
                    "gatekeeper_threshold": GATEKEEPER_EYE_THRESHOLD,
                    "inference_time_ms": elapsed_ms,
                },
            )

    # Layer 2: Main 5-Class Classifier Check
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(input_tensor)
            raw_probs = F.softmax(logits, dim=1).squeeze(0)

    raw_pred_idx = int(torch.argmax(raw_probs).item())
    raw_pred_class = model_classes[raw_pred_idx]
    non_fundus_score: Optional[float] = None

    if OOD_CLASS_NAME in model_classes:
        ood_idx = model_classes.index(OOD_CLASS_NAME)
        non_fundus_score = round(float(raw_probs[ood_idx].item()), 4)
        if gatekeeper_eye_score is None:
            gatekeeper_eye_score = round(1.0 - non_fundus_score, 4)

        if raw_pred_class == OOD_CLASS_NAME or non_fundus_score > L2_NON_FUNDUS_THRESHOLD:
            elapsed_ms = round((time.time() - t0) * 1000.0, 2)
            msg = (
                "Gambar ditolak oleh Model Utama: Citra tidak memenuhi kriteria "
                "foto fundus retina yang valid."
            )
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                content={
                    "status": "rejected_ood",
                    "rejected_by": "layer2_5class_non_fundus",
                    "filename": file.filename or "uploaded_image",
                    "detail": msg,
                    "message": msg,
                    "gatekeeper_eye_score": gatekeeper_eye_score,
                    "non_fundus_score": non_fundus_score,
                    "non_fundus_threshold": L2_NON_FUNDUS_THRESHOLD,
                    "inference_time_ms": elapsed_ms,
                },
            )

    # Renormalize across the 4 medical classes
    med_raw = {
        cls_name: float(raw_probs[model_classes.index(cls_name)].item())
        for cls_name in CLASSES
        if cls_name in model_classes
    }
    med_sum = max(1e-8, sum(med_raw.values()))
    prob_dict = {cls_name: round(med_raw[cls_name] / med_sum, 4) for cls_name in CLASSES}
    predicted_class = max(med_raw, key=med_raw.get)
    pred_conf = float(med_raw[predicted_class] / med_sum)

    is_confident = bool(pred_conf >= CONFIDENCE_THRESHOLD)
    diagnosis_status = "confident" if is_confident else "uncertain"

    notes_parts = []
    if not is_confident:
        notes_parts.append(
            f"Prediction confidence ({pred_conf * 100:.1f}%) is below the {CONFIDENCE_THRESHOLD * 100:.0f}% threshold. "
            "Re-imaging or specialized ophthalmologic review is recommended."
        )
    if blur_assessment.warning:
        notes_parts.append(blur_assessment.warning)
    clinical_notes = " ".join(notes_parts) if notes_parts else None

    target_raw_idx = model_classes.index(predicted_class)
    gradcam_b64 = generate_gradcam_base64(prep_rgb, target_raw_idx)
    elapsed_ms = round((time.time() - t0) * 1000.0, 2)

    return PredictionResponse(
        status="success",
        filename=file.filename or "uploaded_image",
        predicted_class=predicted_class,
        confidence=round(pred_conf, 4),
        confidence_percentage=f"{pred_conf * 100:.2f}%",
        confidence_threshold=CONFIDENCE_THRESHOLD,
        is_confident=is_confident,
        diagnosis_status=diagnosis_status,
        gatekeeper_eye_score=gatekeeper_eye_score,
        non_fundus_score=non_fundus_score,
        blur_assessment=blur_assessment,
        probabilities=prob_dict,
        gradcam_base64=gradcam_b64,
        inference_time_ms=elapsed_ms,
        clinical_notes=clinical_notes,
    )


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> str:
    device_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else f"CPU ({platform.system()})"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>AI Sentinel — Iris Vision Ocular Diagnostics</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    .dragover {{ border-color: #38bdf8 !important; background-color: rgba(14, 165, 233, 0.08) !important; }}
  </style>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen font-sans">
  <div class="max-w-6xl mx-auto px-4 py-8">
    <header class="flex flex-col md:flex-row justify-between items-start md:items-center pb-6 border-b border-slate-800 gap-4">
      <div class="flex items-center gap-3">
        <div class="h-11 w-11 rounded-xl bg-gradient-to-tr from-cyan-500 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20 text-2xl">👁️</div>
        <div>
          <h1 class="text-2xl font-black tracking-tight text-white">AI Sentinel · Iris Vision</h1>
          <p class="text-xs text-slate-400">2-Layer Defense-in-Depth OOD Guard &amp; Ocular Disease Classification (Threshold: {int(CONFIDENCE_THRESHOLD * 100)}%)</p>
        </div>
      </div>
      <div class="flex flex-wrap items-center gap-2">
        <span class="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
          <span class="h-2 w-2 rounded-full bg-emerald-400 animate-pulse"></span> {device_name}
        </span>
        <a href="/docs" class="px-3 py-1 rounded-full text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700">Swagger /docs</a>
      </div>
    </header>

    <div class="grid grid-cols-1 lg:grid-cols-12 gap-8 mt-8">
      <div class="lg:col-span-5 space-y-6">
        <div class="bg-slate-900/70 rounded-2xl p-6 border border-slate-800 shadow-xl">
          <h2 class="text-base font-bold text-white mb-4">📥 Upload Retinal Fundus Image</h2>
          <div id="drop-zone" class="border-2 border-dashed border-slate-700 rounded-xl p-6 text-center cursor-pointer hover:border-slate-500 transition-all bg-slate-950/50">
            <input type="file" id="file-input" accept="image/jpeg,image/png" class="hidden">
            <div id="drop-placeholder" class="space-y-2 py-4">
              <div class="text-3xl">📸</div>
              <p class="text-sm font-medium text-slate-200">Drag &amp; drop retinal fundus image</p>
              <p class="text-xs text-slate-400">or click to browse (JPEG, PNG &ge; 224&times;224 px)</p>
            </div>
            <img id="image-preview" class="hidden max-h-64 mx-auto rounded-lg border border-slate-700 object-cover" alt="Preview">
          </div>

          <div class="mt-4 flex gap-3">
            <button id="predict-btn" disabled class="flex-1 py-3 px-4 rounded-xl font-semibold text-white bg-cyan-600 hover:bg-cyan-500 disabled:opacity-40 disabled:cursor-not-allowed transition-all shadow-lg shadow-cyan-600/25 flex items-center justify-center gap-2">
              <span id="btn-spinner" class="hidden animate-spin h-4 w-4 border-2 border-white border-t-transparent rounded-full"></span>
              <span id="btn-text">Analyze Image</span>
            </button>
            <button id="clear-btn" class="py-3 px-4 rounded-xl font-semibold text-slate-400 hover:text-white bg-slate-800 hover:bg-slate-700 border border-slate-700">Clear</button>
          </div>
        </div>
      </div>

      <div class="lg:col-span-7">
        <div class="bg-slate-900/70 rounded-2xl p-6 border border-slate-800 shadow-xl min-h-[460px] flex flex-col justify-center">
          <div id="empty-state" class="text-center py-16 text-slate-500">
            <div class="text-5xl mb-3">🩺</div>
            <p class="text-base font-medium">Awaiting Input Image</p>
            <p class="text-xs mt-1">Protected by Layer-1 Binary Gatekeeper &amp; Layer-2 5-Class OOD Filter</p>
          </div>

          <div id="ood-alert" class="hidden p-5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 space-y-2">
            <div class="text-base font-bold text-rose-400">⛔ Out-of-Distribution Image Rejected</div>
            <p id="ood-detail" class="text-xs"></p>
            <p id="ood-score" class="text-xs font-mono text-rose-300/80"></p>
          </div>

          <div id="result-content" class="hidden space-y-5">
            <div class="flex flex-wrap items-center justify-between gap-3 p-4 rounded-xl bg-slate-950/70 border border-slate-800">
              <div>
                <p class="text-[11px] uppercase tracking-wider text-slate-400 font-bold">Predicted Diagnosis</p>
                <div class="flex items-center gap-2.5 mt-1">
                  <h3 id="res-class" class="text-2xl font-black capitalize text-white">---</h3>
                  <span id="res-status-badge" class="px-2.5 py-0.5 rounded-full text-xs font-bold"></span>
                </div>
              </div>
              <div class="text-right">
                <p class="text-xs text-slate-400">Confidence</p>
                <div id="res-conf" class="text-2xl font-black text-cyan-400">--%</div>
              </div>
            </div>

            <div id="res-notes" class="hidden p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 text-amber-300 text-xs"></div>

            <div class="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
              <div class="flex items-center justify-between px-3 py-2 rounded-lg bg-slate-950/60 border border-slate-800">
                <span class="text-slate-400">Sharpness (Laplacian):</span>
                <span id="res-blur" class="font-mono font-semibold">---</span>
              </div>
              <div class="flex items-center justify-between px-3 py-2 rounded-lg bg-slate-950/60 border border-slate-800">
                <span class="text-slate-400">Gatekeeper Eye Score:</span>
                <span id="res-gk" class="font-mono font-semibold text-emerald-400">---</span>
              </div>
            </div>

            <div>
              <h4 class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">Class Probability Distribution</h4>
              <div id="prob-bars" class="space-y-3"></div>
            </div>

            <div class="pt-4 border-t border-slate-800">
              <h4 class="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3">Grad-CAM Visual Attention Map</h4>
              <div class="bg-slate-950 rounded-xl p-3 border border-slate-800 flex justify-center">
                <img id="res-gradcam" class="max-h-72 rounded-lg" alt="Grad-CAM Overlay">
              </div>
            </div>

            <div class="text-[11px] text-slate-500 text-right font-mono" id="res-timing">Latency: -- ms</div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const imagePreview = document.getElementById('image-preview');
    const dropPlaceholder = document.getElementById('drop-placeholder');
    const predictBtn = document.getElementById('predict-btn');
    const clearBtn = document.getElementById('clear-btn');
    const btnSpinner = document.getElementById('btn-spinner');
    const btnText = document.getElementById('btn-text');
    const emptyState = document.getElementById('empty-state');
    const oodAlert = document.getElementById('ood-alert');
    const resultContent = document.getElementById('result-content');
    let selectedFile = null;

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => {{ e.preventDefault(); dropZone.classList.add('dragover'); }});
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', (e) => {{
      e.preventDefault();
      dropZone.classList.remove('dragover');
      if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    }});
    fileInput.addEventListener('change', (e) => {{ if (e.target.files.length) handleFile(e.target.files[0]); }});

    function handleFile(file) {{
      selectedFile = file;
      const reader = new FileReader();
      reader.onload = (e) => {{
        imagePreview.src = e.target.result;
        imagePreview.classList.remove('hidden');
        dropPlaceholder.classList.add('hidden');
        predictBtn.disabled = false;
      }};
      reader.readAsDataURL(file);
    }}

    clearBtn.addEventListener('click', () => {{
      selectedFile = null;
      fileInput.value = '';
      imagePreview.classList.add('hidden');
      dropPlaceholder.classList.remove('hidden');
      predictBtn.disabled = true;
      emptyState.classList.remove('hidden');
      oodAlert.classList.add('hidden');
      resultContent.classList.add('hidden');
    }});

    predictBtn.addEventListener('click', async () => {{
      if (!selectedFile) return;
      predictBtn.disabled = true;
      btnSpinner.classList.remove('hidden');
      btnText.textContent = 'Analyzing...';

      const formData = new FormData();
      formData.append('file', selectedFile);

      try {{
        const response = await fetch('/api/v1/predict', {{ method: 'POST', body: formData }});
        const data = await response.json();
        if (response.status === 422 && data.status === 'rejected_ood') {{
          emptyState.classList.add('hidden');
          resultContent.classList.add('hidden');
          oodAlert.classList.remove('hidden');
          document.getElementById('ood-detail').textContent = data.detail;
          document.getElementById('ood-score').textContent =
            `Rejected by: ${{data.rejected_by}} | Gatekeeper Eye Score: ${{(data.gatekeeper_eye_score * 100).toFixed(2)}}%`;
          return;
        }}
        if (!response.ok) throw new Error(data.detail || response.statusText);
        renderResults(data);
      }} catch (err) {{
        alert('Error: ' + err.message);
      }} finally {{
        predictBtn.disabled = false;
        btnSpinner.classList.add('hidden');
        btnText.textContent = 'Analyze Image';
      }}
    }});

    function renderResults(data) {{
      emptyState.classList.add('hidden');
      oodAlert.classList.add('hidden');
      resultContent.classList.remove('hidden');

      document.getElementById('res-class').textContent = data.predicted_class.replace('_', ' ');
      document.getElementById('res-conf').textContent = data.confidence_percentage;

      const badge = document.getElementById('res-status-badge');
      if (data.is_confident) {{
        badge.textContent = 'CONFIDENT (>={int(CONFIDENCE_THRESHOLD * 100)}%)';
        badge.className = 'px-2.5 py-0.5 rounded-full text-xs font-bold bg-emerald-500/20 text-emerald-400 border border-emerald-500/30';
      }} else {{
        badge.textContent = 'UNCERTAIN (<{int(CONFIDENCE_THRESHOLD * 100)}%)';
        badge.className = 'px-2.5 py-0.5 rounded-full text-xs font-bold bg-amber-500/20 text-amber-400 border border-amber-500/30';
      }}

      const notesEl = document.getElementById('res-notes');
      if (data.clinical_notes) {{
        notesEl.textContent = '⚠️ ' + data.clinical_notes;
        notesEl.classList.remove('hidden');
      }} else {{
        notesEl.classList.add('hidden');
      }}

      const blurEl = document.getElementById('res-blur');
      const b = data.blur_assessment;
      blurEl.textContent = `${{b.laplacian_variance.toFixed(1)}} (${{b.is_blurry ? 'BLURRY' : 'SHARP'}})`;
      blurEl.className = b.is_blurry ? 'font-mono font-semibold text-amber-400' : 'font-mono font-semibold text-emerald-400';

      const gkEl = document.getElementById('res-gk');
      gkEl.textContent = data.gatekeeper_eye_score != null ? `${{(data.gatekeeper_eye_score * 100).toFixed(2)}}%` : 'N/A';

      const bars = document.getElementById('prob-bars');
      bars.innerHTML = '';
      for (const [cls, prob] of Object.entries(data.probabilities)) {{
        const pct = (prob * 100).toFixed(1);
        const isPred = cls === data.predicted_class;
        bars.innerHTML += `
          <div>
            <div class="flex justify-between text-xs mb-1">
              <span class="capitalize ${{isPred ? 'text-white font-bold' : 'text-slate-400'}}">${{cls.replace('_', ' ')}}</span>
              <span class="${{isPred ? 'text-cyan-400 font-bold' : 'text-slate-400'}}">${{pct}}%</span>
            </div>
            <div class="w-full bg-slate-950 rounded-full h-2 overflow-hidden">
              <div class="bg-gradient-to-r from-cyan-500 to-blue-500 h-2 rounded-full" style="width: ${{pct}}%"></div>
            </div>
          </div>`;
      }}

      document.getElementById('res-gradcam').src = data.gradcam_base64;
      document.getElementById('res-timing').textContent = `Inference Latency: ${{data.inference_time_ms}} ms`;
    }}
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
