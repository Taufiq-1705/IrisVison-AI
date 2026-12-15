"""Resumable, OOM-Safe 5-Stage Hyperparameter Tuning Runner for AI Sentinel (Iris Vision).

Features:
- Strict Non-Destructive Isolation: Never modifies `models/*` or `app/main.py`.
  All checkpoints, logs, and artifacts live under `experiments/tuning_runs/`,
  with summaries written to `outputs/tuning_results.csv` and `outputs/tuning_summary.md`.
- 100% Auto-Resumable (`--resume`):
  - Skips `COMPLETED` experiments recorded in `state.json`.
  - Resumes interrupted `RUNNING` experiments from `last_checkpoint.pth` (`epoch + 1`)
    restoring model, optimizer, scheduler, GradScaler, history, and early-stopping state.
  - Flushes `state.json` and `outputs/tuning_results.csv` immediately after every stage/run.
- RTX 3050 6GB VRAM Guardrails:
  - AMP FP16 (`torch.amp.autocast('cuda')` + `torch.amp.GradScaler('cuda')`).
  - Automatic `torch.cuda.OutOfMemoryError` recovery: halves `batch_size` (min 4),
    doubles `grad_accum_steps` to preserve effective batch size, clears VRAM, and retries (max 2x).
  - Explicit `del`, `gc.collect()`, and `torch.cuda.empty_cache()` after every experiment.
- 5-Stage Staged Ablation:
  - Stage 1: Resolution (`224`, `256`, `300`) & Fundus Preprocessing (`ROI`, `CLAHE LAB`, `Ben Graham`).
  - Stage 2: Partial/2-Phase Unfreezing, Differential LR & Schedulers (`Cosine+Warmup`, `OneCycleLR`).
  - Stage 3: Loss (`CE+LS`, `Class-Weighted Focal`), Regularization & Fundus+JPEG Augmentation.
  - Stage 4: 5-View Test-Time Augmentation (TTA) & Validation Temperature Scaling (ECE + 90% threshold).
  - Stage 5: Fair ResNet-50 5-Class Benchmark with Winning Config + Exact McNemar Significance Test.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime
import gc
import io
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASSES,
    CLASSES_5,
    CONFIDENCE_THRESHOLD,
    DATASET_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    L2_NON_FUNDUS_THRESHOLD,
    OOD_CLASS_NAME,
    OUTPUTS_DIR,
    SEED,
    get_device,
)
from src.dataset import compute_class_weights, get_5class_split_dataframes
from src.model import build_model
from src.preprocess import apply_clahe_lab, safe_crop_fundus_roi

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "experiments" / "tuning_config.json"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "experiments" / "tuning_runs"
DEFAULT_RESULTS_CSV = OUTPUTS_DIR / "tuning_results.csv"
DEFAULT_SUMMARY_MD = OUTPUTS_DIR / "tuning_summary.md"


# ==============================================================================
# Reproducibility & Memory Cleanup
# ==============================================================================
def seed_everything(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def cleanup_cuda_memory() -> None:
    """Force Python GC and release cached CUDA blocks."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically via temporary file swap so interrupted writes never corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
    tmp_path.replace(path)


# ==============================================================================
# Fundus Preprocessing & Domain-Specific Augmentations (100% Fundus Lock)
# ==============================================================================
def apply_ben_graham_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Apply Ben Graham local average color subtraction to highlight retinal lesions/vessels."""
    h, w = img_bgr.shape[:2]
    sigma = max(1.0, min(h, w) / 30.0)
    local_avg = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=sigma)
    enhanced = cv2.addWeighted(img_bgr, 4.0, local_avg, -4.0, 128.0)
    return np.clip(enhanced, 0, 255).astype(np.uint8)


def preprocess_fundus_variant(
    img_bgr: np.ndarray,
    target_size: Tuple[int, int],
    preprocess_mode: str = "roi_only",
) -> np.ndarray:
    """Uniform 100% fundus ROI crop + target resize + selectable contrast enhancement -> RGB uint8."""
    cropped = safe_crop_fundus_roi(img_bgr, class_name=None)
    h, w = cropped.shape[:2]
    tw, th = target_size
    interp = cv2.INTER_AREA if (h > th or w > tw) else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (tw, th), interpolation=interp)

    mode = preprocess_mode.lower().strip()
    if mode == "roi_only":
        out_bgr = resized
    elif mode == "roi_clahe_lab":
        out_bgr = apply_clahe_lab(resized)
    elif mode == "roi_bengraham":
        out_bgr = apply_ben_graham_bgr(resized)
    else:
        raise ValueError(f"Unsupported preprocess_mode '{preprocess_mode}'.")

    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


class RandomJPEGCompression:
    """Simulate real-world WhatsApp/upload JPEG re-compression artifacts during training."""

    def __init__(self, quality_min: int = 60, quality_max: int = 95, p: float = 0.65) -> None:
        self.quality_min = int(quality_min)
        self.quality_max = int(quality_max)
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        q = random.randint(self.quality_min, self.quality_max)
        buf = io.BytesIO()
        rgb_img = img.convert("RGB") if img.mode != "RGB" else img
        rgb_img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB").copy()


def build_transforms(
    is_train: bool,
    aug_mode: str = "standard",
    jpeg_quality_range: Tuple[int, int] = (60, 95),
) -> transforms.Compose:
    """Construct training or evaluation torchvision transforms."""
    if not is_train:
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    mode = aug_mode.lower().strip()
    if mode == "fundus_jpeg":
        q_min, q_max = int(jpeg_quality_range[0]), int(jpeg_quality_range[1])
        return transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=180),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02),
                RandomJPEGCompression(quality_min=q_min, quality_max=q_max, p=0.65),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class TuningFundusDataset(Dataset):
    """5-Class Fundus Dataset supporting custom resolution, preprocessing modes, and RAM caching."""

    def __init__(
        self,
        df: pd.DataFrame,
        target_size: Tuple[int, int],
        preprocess_mode: str,
        transform: Callable,
        preload_in_memory: bool = True,
        preload_workers: int = 8,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.target_size = target_size
        self.preprocess_mode = preprocess_mode
        self.transform = transform
        self._cached_rgb: Optional[List[np.ndarray]] = None

        if preload_in_memory and len(self.df) > 0:
            filepaths = self.df["filepath"].tolist()
            with ThreadPoolExecutor(max_workers=preload_workers) as pool:
                self._cached_rgb = list(pool.map(self._load_one, filepaths))

    def _load_one(self, filepath: str) -> np.ndarray:
        img_bgr = cv2.imread(filepath, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise IOError(f"Failed to read image: {filepath}")
        return preprocess_fundus_variant(img_bgr, self.target_size, self.preprocess_mode)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        label_idx = int(self.df.iloc[idx]["label_idx"])
        img_rgb = (
            self._cached_rgb[idx]
            if self._cached_rgb is not None
            else self._load_one(str(self.df.iloc[idx]["filepath"]))
        )
        return self.transform(Image.fromarray(img_rgb)), label_idx


# ==============================================================================
# Loss Functions, Model Unfreezing, & Schedulers
# ==============================================================================
class ClassWeightedFocalLoss(nn.Module):
    """Multi-class Focal Loss with optional per-class inverse-frequency weights."""

    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        focal_factor = (1.0 - pt).clamp(min=0.0) ** self.gamma
        loss = -focal_factor * log_pt
        if self.weight is not None:
            w = self.weight.gather(0, targets)
            return (loss * w).sum() / w.sum().clamp(min=1e-8)
        return loss.mean()


def build_criterion(
    cfg: dict,
    class_weights: torch.Tensor,
    device: torch.device,
) -> nn.Module:
    loss_type = str(cfg.get("loss_type", "ce")).lower().strip()
    use_weights = bool(cfg.get("use_class_weights", True))
    weights = class_weights.to(device) if use_weights else None

    if loss_type == "focal":
        return ClassWeightedFocalLoss(weight=weights, gamma=float(cfg.get("focal_gamma", 2.0))).to(device)
    return nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=float(cfg.get("label_smoothing", 0.05)),
    ).to(device)


def set_head_dropout(model: nn.Module, head_dropout: List[float]) -> None:
    """Update dropout probabilities in `EyeDiseaseClassifier.head` without changing state_dict keys."""
    drop_layers = [m for m in model.head.modules() if isinstance(m, nn.Dropout)]
    for idx, layer in enumerate(drop_layers):
        p_val = float(head_dropout[min(idx, len(head_dropout) - 1)])
        layer.p = p_val


def apply_unfreeze_policy(
    model: nn.Module,
    unfreeze_mode: str,
    unfreeze_fraction: float,
    in_freeze_phase: bool,
) -> List[nn.Module]:
    """Freeze/unfreeze backbone blocks and return list of frozen modules to keep in `.eval()`."""
    blocks = list(model.features.children())
    frozen_modules: List[nn.Module] = []

    if in_freeze_phase:
        for param in model.features.parameters():
            param.requires_grad = False
        frozen_modules = blocks
    elif unfreeze_mode == "partial":
        frac = max(0.05, min(1.0, float(unfreeze_fraction)))
        n_unfreeze = max(1, int(round(len(blocks) * frac)))
        split_idx = max(0, len(blocks) - n_unfreeze)
        for idx, blk in enumerate(blocks):
            trainable = idx >= split_idx
            for param in blk.parameters():
                param.requires_grad = trainable
            if not trainable:
                frozen_modules.append(blk)
    else:
        for param in model.features.parameters():
            param.requires_grad = True
        frozen_modules = []

    for param in model.head.parameters():
        param.requires_grad = True

    for mod in frozen_modules:
        mod.eval()
    return frozen_modules


def set_train_mode_respecting_frozen(model: nn.Module, frozen_modules: List[nn.Module]) -> None:
    """Put trainable modules in train mode while keeping frozen backbone blocks in eval mode."""
    model.train(True)
    for mod in frozen_modules:
        mod.eval()


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: dict,
    in_freeze_phase: bool,
    phase_epochs: int,
    steps_per_epoch: int,
) -> Tuple[torch.optim.Optimizer, Optional[Any], bool]:
    """Return `(optimizer, scheduler, is_batch_level_scheduler)`."""
    weight_decay = float(cfg.get("weight_decay", 1e-4))

    if in_freeze_phase:
        warmup_lr = float(cfg.get("warmup_lr", 1e-3))
        head_params = [p for p in model.head.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(head_params, lr=warmup_lr, weight_decay=weight_decay)
        return optimizer, None, False

    backbone_lr = float(cfg.get("backbone_lr", 1e-4))
    head_lr = float(cfg.get("head_lr", 3e-4))
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params = [p for p in model.head.parameters() if p.requires_grad]

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    param_groups.append({"params": head_params, "lr": head_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    sched_name = str(cfg.get("scheduler", "cosine_warmup")).lower().strip()

    if sched_name == "onecycle":
        total_steps = max(1, phase_epochs * max(1, steps_per_epoch))
        max_lrs = [backbone_lr, head_lr] if backbone_params else [head_lr]
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lrs,
            total_steps=total_steps,
            pct_start=min(0.3, 2.0 / max(3.0, float(phase_epochs))),
            anneal_strategy="cos",
        )
        return optimizer, scheduler, True

    warmup_epochs = int(cfg.get("warmup_epochs", 1))
    if sched_name == "cosine_warmup" and warmup_epochs > 0 and phase_epochs > warmup_epochs:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.25,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, phase_epochs - warmup_epochs),
            eta_min=1e-6,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_epochs],
        )
        return optimizer, scheduler, False

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, phase_epochs), eta_min=1e-6
    )
    return optimizer, scheduler, False


# ==============================================================================
# Calibration, TTA, ECE, OOD @ 90%, Latency, & McNemar Metrics
# ==============================================================================
TTA_VIEWS = ("orig", "hflip", "vflip", "rot90", "rot270")


def apply_tta_view(x: torch.Tensor, view: str) -> torch.Tensor:
    if view == "orig":
        return x
    if view == "hflip":
        return torch.flip(x, dims=[3])
    if view == "vflip":
        return torch.flip(x, dims=[2])
    if view == "rot90":
        return torch.rot90(x, k=1, dims=[2, 3])
    if view == "rot270":
        return torch.rot90(x, k=3, dims=[2, 3])
    raise ValueError(f"Unknown TTA view '{view}'.")


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    use_tta: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect raw (or 5-view TTA averaged) logits `[N, C]` and integer labels `[N]`."""
    model.eval()
    logits_list: List[np.ndarray] = []
    labels_list: List[int] = []
    views = TTA_VIEWS if use_tta else ("orig",)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        acc_logits: Optional[torch.Tensor] = None
        for view in views:
            aug_imgs = apply_tta_view(images, view)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(aug_imgs).float()
            acc_logits = out if acc_logits is None else (acc_logits + out)
        mean_logits = acc_logits / float(len(views))
        logits_list.append(mean_logits.cpu().numpy())
        labels_list.extend(labels.numpy().tolist())

    return np.concatenate(logits_list, axis=0), np.array(labels_list, dtype=np.int64)


def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Optimize scalar temperature `T > 0` on validation logits minimizing NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)

    # Fine 1D grid search over convex NLL objective + LBFGS polish
    grid = np.linspace(0.20, 5.00, 481)
    best_t = 1.0
    best_nll = float(F.cross_entropy(logits_t, labels_t).item())
    with torch.no_grad():
        for cand_t in grid:
            nll = float(F.cross_entropy(logits_t / float(cand_t), labels_t).item())
            if nll < best_nll:
                best_nll = nll
                best_t = float(cand_t)

    log_t = nn.Parameter(torch.tensor([math.log(best_t)], dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_t], lr=0.05, max_iter=60)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_t).clamp(min=0.05, max=10.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    polished_t = float(torch.exp(log_t).clamp(min=0.05, max=10.0).item())
    with torch.no_grad():
        polished_nll = float(F.cross_entropy(logits_t / polished_t, labels_t).item())
    return round(polished_t if polished_nll <= best_nll else best_t, 4)


def logits_to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(1e-4, float(temperature))
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.maximum(1e-12, np.sum(exp_s, axis=1, keepdims=True))


def compute_ece(y_true: np.ndarray, y_probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) across `n_bins` confidence intervals."""
    confidences = np.max(y_probs, axis=1)
    predictions = np.argmax(y_probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences >= lo) & (confidences <= hi if i == n_bins - 1 else confidences < hi)
        prop = float(np.sum(in_bin)) / float(n)
        if prop > 0.0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            ece += prop * abs(avg_acc - avg_conf)
    return float(ece)


def evaluate_predictions_comprehensive(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: List[str] = CLASSES_5,
    conf_threshold: float = CONFIDENCE_THRESHOLD,
    l2_ood_threshold: float = L2_NON_FUNDUS_THRESHOLD,
) -> Dict[str, Any]:
    """Compute 5-class metrics, per-class recall, ECE, and 90% threshold OOD & medical metrics."""
    y_pred = np.argmax(y_probs, axis=1)
    labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    per_cls_recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_cls_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    ece = compute_ece(y_true, y_probs, n_bins=15)

    ood_idx = class_names.index(OOD_CLASS_NAME)
    med_indices = [i for i, c in enumerate(class_names) if c != OOD_CLASS_NAME]

    ood_mask = y_true == ood_idx
    eye_mask = ~ood_mask
    n_ood = max(1, int(np.sum(ood_mask)))
    n_eye = max(1, int(np.sum(eye_mask)))

    # Production Layer-2 OOD filter (`argmax == non_fundus` OR `P(non_fundus) > 0.40`)
    p_non_fundus = y_probs[:, ood_idx]
    l2_rejected = (y_pred == ood_idx) | (p_non_fundus > l2_ood_threshold)
    l2_ood_rej_pct = float(np.sum(l2_rejected[ood_mask])) / float(n_ood) * 100.0

    # Renormalized 4-class medical probabilities (matching `app/main.py` step 5)
    med_raw = y_probs[:, med_indices]
    med_sum = np.maximum(1e-8, np.sum(med_raw, axis=1, keepdims=True))
    med_renorm = med_raw / med_sum
    med_max_conf = np.max(med_renorm, axis=1)
    med_pred_local = np.argmax(med_renorm, axis=1)
    med_pred_global = np.array([med_indices[i] for i in med_pred_local], dtype=np.int64)

    # OOD Rejection / Safe-Block Rate at 90% production confidence threshold:
    # An OOD image is safely blocked if rejected by L2 OR its medical confidence < 90% (`uncertain`)
    ood_blocked_at_90 = l2_rejected | (med_max_conf < conf_threshold)
    ood_rej_90_pct = float(np.sum(ood_blocked_at_90[ood_mask])) / float(n_ood) * 100.0

    # 4-Class ocular accuracy (all valid fundus images, and confident >= 90% subset)
    eye_4cls_acc_pct = float(accuracy_score(y_true[eye_mask], med_pred_global[eye_mask])) * 100.0
    eye_passed_and_conf = eye_mask & (~l2_rejected) & (med_max_conf >= conf_threshold)
    n_eye_conf = int(np.sum(eye_passed_and_conf))
    eye_conf_90_cov_pct = float(n_eye_conf) / float(n_eye) * 100.0
    eye_conf_90_acc_pct = (
        float(accuracy_score(y_true[eye_passed_and_conf], med_pred_global[eye_passed_and_conf])) * 100.0
        if n_eye_conf > 0
        else 0.0
    )

    recall_map = {cls: float(r) for cls, r in zip(class_names, per_cls_recall)}
    f1_map = {cls: float(f) for cls, f in zip(class_names, per_cls_f1)}

    return {
        "test_acc": round(acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_macro_prec": round(macro_prec, 4),
        "test_macro_rec": round(macro_rec, 4),
        "test_ece": round(ece, 4),
        "eye_4class_acc_pct": round(eye_4cls_acc_pct, 2),
        "l2_ood_rejection_pct": round(l2_ood_rej_pct, 2),
        "ood_rejection_90_pct": round(ood_rej_90_pct, 2),
        "eye_conf_90_acc_pct": round(eye_conf_90_acc_pct, 2),
        "eye_conf_90_cov_pct": round(eye_conf_90_cov_pct, 2),
        "recall_per_class": recall_map,
        "f1_per_class": f1_map,
        "y_pred": y_pred,
    }


@torch.no_grad()
def measure_inference_latency_ms(
    model: nn.Module,
    image_size: Tuple[int, int],
    device: torch.device,
    use_amp: bool,
    use_tta: bool = False,
    n_iters: int = 40,
) -> float:
    """Measure average single-image (`batch=1`) forward latency in milliseconds."""
    model.eval()
    dummy = torch.randn(1, 3, image_size[1], image_size[0], device=device)
    views = TTA_VIEWS if use_tta else ("orig",)

    for _ in range(8):
        for v in views:
            with torch.amp.autocast("cuda", enabled=use_amp):
                model(apply_tta_view(dummy, v))
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        for v in views:
            with torch.amp.autocast("cuda", enabled=use_amp):
                model(apply_tta_view(dummy, v))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / float(n_iters), 2)


def mcnemar_exact_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Exact paired McNemar test on identical test samples."""
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    b = int(np.sum(corr_a & ~corr_b))
    c = int(np.sum(~corr_a & corr_b))
    p_val = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "p_value": round(p_val, 4)}


def save_experiment_curves(history: List[dict], best_epoch: int, out_png: Path, title: str) -> None:
    if not history:
        return
    df_h = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    specs = [
        ("train_loss", "val_loss", "Loss"),
        ("train_acc", "val_acc", "Accuracy"),
        ("train_f1", "val_f1", "Macro F1"),
    ]
    for ax, (tr_c, va_c, label) in zip(axes, specs):
        ax.plot(df_h["epoch"], df_h[tr_c], marker="o", markersize=3.5, label="Train")
        ax.plot(df_h["epoch"], df_h[va_c], marker="s", markersize=3.5, label="Val")
        if best_epoch in df_h["epoch"].values:
            bv = df_h.loc[df_h["epoch"] == best_epoch, va_c].values[0]
            ax.scatter([best_epoch], [bv], color="gold", edgecolor="black", s=70, zorder=5, label=f"Best ({best_epoch})")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# State Management, CSV Logger, & Dynamic Winner Inheritance
# ==============================================================================
CSV_COLUMNS = [
    "exp_id",
    "stage",
    "donor_exp_id",
    "status",
    "backbone",
    "image_size",
    "preprocess_mode",
    "unfreeze_mode",
    "unfreeze_fraction",
    "scheduler",
    "backbone_lr",
    "head_lr",
    "loss_type",
    "label_smoothing",
    "weight_decay",
    "aug_mode",
    "use_tta",
    "temperature",
    "batch_size",
    "grad_accum_steps",
    "oom_retries",
    "best_epoch",
    "val_loss",
    "val_acc",
    "val_macro_f1",
    "test_acc",
    "test_macro_f1",
    "eye_4class_acc_pct",
    "recall_cataract",
    "recall_diabetic_retinopathy",
    "recall_glaucoma",
    "recall_non_fundus",
    "recall_normal",
    "l2_ood_rejection_pct",
    "ood_rejection_90_pct",
    "eye_conf_90_acc_pct",
    "eye_conf_90_cov_pct",
    "test_ece",
    "model_size_mb",
    "latency_ms",
    "duration_sec",
    "source_checkpoint",
    "updated_at",
]

S1_RESOLUTION_EXP_IDS: Tuple[str, ...] = (
    "S1_base_224_roi",
    "S1_res256_roi",
    "S1_res300_roi",
)

INHERITABLE_HPARAM_KEYS: Tuple[str, ...] = (
    "image_size",
    "preprocess_mode",
    "unfreeze_mode",
    "unfreeze_fraction",
    "freeze_epochs",
    "warmup_epochs",
    "warmup_lr",
    "backbone_lr",
    "head_lr",
    "scheduler",
    "loss_type",
    "label_smoothing",
    "focal_gamma",
    "use_class_weights",
    "head_dropout",
    "weight_decay",
    "aug_mode",
    "jpeg_quality_range",
)

STALE_CHECK_HPARAM_KEYS: Tuple[str, ...] = (
    "backbone",
    *INHERITABLE_HPARAM_KEYS,
    "use_tta",
    "use_temp_scaling",
)


def load_or_init_state(state_path: Path, all_exp_specs: List[dict]) -> dict:
    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
    else:
        state = {
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "stage_winners": {},
            "experiments": {},
        }

    for spec in all_exp_specs:
        eid = spec["exp_id"]
        if eid not in state["experiments"]:
            state["experiments"][eid] = {
                "exp_id": eid,
                "stage": spec["stage"],
                "status": "PENDING",
                "last_epoch": 0,
                "best_val_macro_f1": None,
                "updated_at": now_iso(),
            }
    atomic_write_json(state_path, state)
    return state


def upsert_results_csv(csv_path: Path, row_dict: Dict[str, Any]) -> None:
    """Immediately flush/upsert one experiment's metrics row to `outputs/tuning_results.csv`."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    clean_row = {col: row_dict.get(col, "") for col in CSV_COLUMNS}

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "exp_id" in df.columns and clean_row["exp_id"] in df["exp_id"].values:
            idx = df.index[df["exp_id"] == clean_row["exp_id"]][0]
            for col, val in clean_row.items():
                df.loc[idx, col] = val
        else:
            df = pd.concat([df, pd.DataFrame([clean_row])], ignore_index=True)
    else:
        df = pd.DataFrame([clean_row], columns=CSV_COLUMNS)

    tmp_csv = csv_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_csv, index=False)
    tmp_csv.replace(csv_path)


def pick_best_experiment(
    candidate_ids: List[str],
    state: dict,
) -> Optional[dict]:
    """Pick completed experiment with highest `val_macro_f1` (tie-breaker: lowest `val_loss`)."""
    completed = []
    for eid in candidate_ids:
        info = state["experiments"].get(eid, {})
        if info.get("status") == "COMPLETED" and info.get("metrics") and info.get("resolved_config"):
            completed.append(info)
    if not completed:
        return None
    completed.sort(
        key=lambda x: (
            float(x["metrics"].get("val_macro_f1", -1.0)),
            -float(x["metrics"].get("val_loss", 999.0)),
        ),
        reverse=True,
    )
    return completed[0]


def _verify_candidates_completed(
    candidate_ids: List[str],
    state: dict,
    context_label: str,
    allow_partial: bool = False,
) -> None:
    """Ensure all prerequisite candidate runs finished before selecting a stage winner."""
    if allow_partial:
        return
    missing = [
        eid
        for eid in candidate_ids
        if state.get("experiments", {}).get(eid, {}).get("status") != "COMPLETED"
    ]
    if missing:
        raise RuntimeError(
            f"{context_label} requires all upstream candidates to be COMPLETED first; "
            f"missing/incomplete: {missing}"
        )


def select_s1_resolution_winner(
    state: dict,
    resolution_exp_ids: Optional[List[str]] = None,
    allow_partial: bool = False,
) -> Optional[dict]:
    """Argmax `val_macro_f1` over ALL 3 Stage-1 resolution runs (`224`, `256`, `300`)."""
    candidates = list(resolution_exp_ids) if resolution_exp_ids else list(S1_RESOLUTION_EXP_IDS)
    # Guarantee `S1_base_224_roi`, `S1_res256_roi`, `S1_res300_roi` are all included
    for req_id in S1_RESOLUTION_EXP_IDS:
        if req_id not in candidates and req_id in state.get("experiments", {}):
            candidates.insert(0, req_id)
    _verify_candidates_completed(
        candidates, state, "Stage-1 3-way resolution selection", allow_partial=allow_partial
    )
    return pick_best_experiment(candidates, state)


def select_stage1_winner(
    state: dict,
    stage_exp_ids: Dict[int, List[str]],
    allow_partial: bool = False,
) -> Optional[dict]:
    """Argmax `val_macro_f1` over ALL 5 Stage-1 runs (including `roi_only`, `clahe`, `bengraham`)."""
    candidates = list(stage_exp_ids.get(1, []))
    _verify_candidates_completed(
        candidates, state, "Stage-1 -> Stage-2 5-way winner selection", allow_partial=allow_partial
    )
    return pick_best_experiment(candidates, state)


def select_stage1_2_winner(
    state: dict,
    stage_exp_ids: Dict[int, List[str]],
    allow_partial: bool = False,
) -> Optional[dict]:
    """Cumulative monotonic argmax `val_macro_f1` over `Stage 1 U Stage 2` for Stage 3."""
    candidates = list(stage_exp_ids.get(1, [])) + list(stage_exp_ids.get(2, []))
    _verify_candidates_completed(
        candidates, state, "Stage 1-2 -> Stage 3 cumulative winner selection", allow_partial=allow_partial
    )
    return pick_best_experiment(candidates, state)


def select_mobilenetv2_winner(
    state: dict,
    stage_exp_ids: Dict[int, List[str]],
    allow_partial: bool = False,
) -> Optional[dict]:
    """Select the SINGLE highest `val_macro_f1` MobileNetV2 run across ALL Stage 1-3 (`S1_*`, `S2_*`, `S3_*`).

    Used identically by Stage 4 (`S4_tta_eval`, `S4_temp_scaling`), Stage 5 (`S5_resnet50_winner`),
    and Table 2 Head-to-Head benchmark so MobileNetV2 vs ResNet-50 is 100% apples-to-apples.
    """
    candidates = (
        list(stage_exp_ids.get(1, []))
        + list(stage_exp_ids.get(2, []))
        + list(stage_exp_ids.get(3, []))
    )
    _verify_candidates_completed(
        candidates, state, "Stage 1-3 unified MobileNetV2 winner selection", allow_partial=allow_partial
    )
    return pick_best_experiment(candidates, state)


def default_batch_and_accum_for(
    backbone: str,
    image_size: int,
    effective_batch_target: int = 32,
) -> Tuple[int, int]:
    """Compute VRAM-safe initial `(batch_size, grad_accum_steps)` preserving effective batch size."""
    bb = backbone.lower().strip()
    if bb == "resnet50":
        bs = 8 if image_size >= 300 else 16
    else:
        bs = 16 if image_size >= 300 else 32
    bs = min(bs, max(4, effective_batch_target))
    accum = max(1, effective_batch_target // bs)
    return bs, accum


def resolve_experiment_config(
    exp_spec: dict,
    defaults: dict,
    state: dict,
    stage_exp_ids: Dict[int, List[str]],
    effective_batch_target: int = 32,
    allow_partial_prereqs: bool = True,
) -> Tuple[dict, Optional[str]]:
    """Build concrete hyperparameters for `exp_spec`, inheriting prior stage winners deterministically."""
    cfg = copy.deepcopy(defaults)
    donor_exp_id: Optional[str] = None
    stage_num = int(exp_spec["stage"])

    # 1. Stage-level winner inheritance
    if stage_num == 1 and "inherit_resolution_from" in exp_spec:
        res_winner = select_s1_resolution_winner(
            state,
            resolution_exp_ids=list(exp_spec["inherit_resolution_from"]),
            allow_partial=allow_partial_prereqs,
        )
        if res_winner is not None:
            cfg["image_size"] = int(res_winner["resolved_config"]["image_size"])
            donor_exp_id = res_winner["exp_id"]
        else:
            cfg["image_size"] = int(exp_spec.get("fallback_image_size", 256))
    elif stage_num == 2:
        s1_winner = select_stage1_winner(state, stage_exp_ids, allow_partial=allow_partial_prereqs)
        if s1_winner is not None:
            for key in INHERITABLE_HPARAM_KEYS:
                if key in s1_winner["resolved_config"]:
                    cfg[key] = copy.deepcopy(s1_winner["resolved_config"][key])
            donor_exp_id = s1_winner["exp_id"]
    elif stage_num == 3:
        s12_winner = select_stage1_2_winner(state, stage_exp_ids, allow_partial=allow_partial_prereqs)
        if s12_winner is not None:
            for key in INHERITABLE_HPARAM_KEYS:
                if key in s12_winner["resolved_config"]:
                    cfg[key] = copy.deepcopy(s12_winner["resolved_config"][key])
            donor_exp_id = s12_winner["exp_id"]
    elif stage_num in (4, 5):
        mnv2_winner = select_mobilenetv2_winner(state, stage_exp_ids, allow_partial=allow_partial_prereqs)
        if mnv2_winner is not None:
            for key in INHERITABLE_HPARAM_KEYS:
                if key in mnv2_winner["resolved_config"]:
                    cfg[key] = copy.deepcopy(mnv2_winner["resolved_config"][key])
            donor_exp_id = mnv2_winner["exp_id"]

    # 2. Apply explicit experiment overrides
    overrides = copy.deepcopy(exp_spec.get("overrides", {}))
    cfg.update(overrides)

    # 3. Assign VRAM-safe `(batch_size, grad_accum_steps)` for `(backbone, image_size)` preserving effective batch size
    bs_default, ga_default = default_batch_and_accum_for(
        str(cfg.get("backbone", "mobilenet_v2")),
        int(cfg.get("image_size", 224)),
        effective_batch_target=effective_batch_target,
    )
    if "batch_size" not in overrides or (
        str(cfg.get("backbone")) == "resnet50" and int(cfg.get("image_size", 224)) >= 300
    ):
        cfg["batch_size"] = bs_default
        cfg["grad_accum_steps"] = ga_default

    # 4. Deterministically resolve `"use_tta": "auto_best"` so saved & expected configs match on `--resume`
    if cfg.get("use_tta") == "auto_best":
        if not allow_partial_prereqs:
            _verify_candidates_completed(
                ["S4_tta_eval"], state, "S4_temp_scaling auto_best TTA resolution", allow_partial=False
            )
        donor_val_f1 = float(
            state.get("experiments", {}).get(donor_exp_id or "", {}).get("metrics", {}).get("val_macro_f1", 0.0)
        )
        tta_val_f1 = float(
            state.get("experiments", {}).get("S4_tta_eval", {}).get("metrics", {}).get("val_macro_f1", -1.0)
        )
        cfg["use_tta"] = bool(tta_val_f1 >= donor_val_f1)

    return cfg, donor_exp_id


def is_completed_experiment_stale(
    exp_spec: dict,
    exp_state: dict,
    expected_cfg: dict,
    expected_donor: Optional[str],
    state: dict,
) -> Tuple[bool, str]:
    """Detect whether a COMPLETED downstream experiment is stale due to an upstream winner/config change.

    OOM Safety Rule: differences solely in `batch_size` and `grad_accum_steps` produced by
    OOM auto-recovery (where `batch_size * grad_accum_steps` effective batch size is preserved
    or `oom_retries > 0`) are NEVER treated as stale, preventing restart loops during `--resume`.
    """
    saved_donor = exp_state.get("donor_exp_id")
    if saved_donor != expected_donor:
        return True, f"donor changed ({saved_donor} -> {expected_donor})"

    # For eval-only Stage 4 experiments, also detect if the same donor checkpoint was re-trained
    if exp_spec.get("eval_only", False) and expected_donor:
        saved_donor_ts = exp_state.get("donor_updated_at")
        cur_donor_ts = state.get("experiments", {}).get(expected_donor, {}).get("updated_at")
        if saved_donor_ts and cur_donor_ts and saved_donor_ts != cur_donor_ts:
            return True, f"donor checkpoint '{expected_donor}' was re-trained ({saved_donor_ts} -> {cur_donor_ts})"

    saved_cfg = exp_state.get("resolved_config") or {}
    for key in STALE_CHECK_HPARAM_KEYS:
        if key in expected_cfg and saved_cfg.get(key) != expected_cfg.get(key):
            return True, f"inherited/resolved '{key}' changed ({saved_cfg.get(key)} -> {expected_cfg.get(key)})"

    saved_bs = int(saved_cfg.get("batch_size", 32))
    saved_ga = int(saved_cfg.get("grad_accum_steps", 1))
    exp_bs = int(expected_cfg.get("batch_size", 32))
    exp_ga = int(expected_cfg.get("grad_accum_steps", 1))
    oom_retries = int(exp_state.get("metrics", {}).get("oom_retries", 0))
    if (saved_bs * saved_ga) != (exp_bs * exp_ga) and oom_retries == 0:
        return True, f"effective_batch_size changed ({saved_bs * saved_ga} -> {exp_bs * exp_ga})"

    return False, ""


# ==============================================================================
# Core Single-Experiment Training & Evaluation Loop (Resumable + OOM-Safe)
# ==============================================================================
def train_one_epoch_accum(
    model: nn.Module,
    frozen_modules: List[nn.Module],
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int,
    batch_scheduler: Optional[Any] = None,
    max_batch_sched_steps: int = 0,
    current_batch_sched_steps: int = 0,
) -> Tuple[float, float, float, int]:
    """Run 1 AMP training epoch with gradient accumulation and safe OneCycleLR stepping."""
    set_train_mode_respecting_frozen(model, frozen_modules)
    running_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    optimizer.zero_grad(set_to_none=True)
    num_batches = len(loader)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    for step_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            raw_loss = criterion(logits, labels)
            scaled_loss = raw_loss / float(grad_accum_steps)

        scaler.scale(scaled_loss).backward()

        is_step = ((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == num_batches)
        if is_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            prev_scale = scaler.get_scale() if use_amp else 1.0
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            new_scale = scaler.get_scale() if use_amp else 1.0
            step_was_applied = (not use_amp) or (new_scale >= prev_scale)
            if (
                batch_scheduler is not None
                and step_was_applied
                and current_batch_sched_steps < max_batch_sched_steps
            ):
                batch_scheduler.step()
                current_batch_sched_steps += 1

        running_loss += float(raw_loss.item()) * images.size(0)
        preds = torch.argmax(logits.detach(), dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    n_total = max(1, len(all_labels))
    avg_loss = running_loss / float(n_total)
    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, current_batch_sched_steps


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        running_loss += float(loss.item()) * images.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    n_total = max(1, len(all_labels))
    return (
        running_loss / float(n_total),
        float(accuracy_score(all_labels, all_preds)),
        float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
    )


def execute_training_experiment(
    exp_spec: dict,
    cfg: dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hw_cfg: dict,
    runs_dir: Path,
    state: dict,
    state_path: Path,
    seed: int,
    stop_after_epoch: Optional[int] = None,
) -> Dict[str, Any]:
    """Train & evaluate one experiment with epoch-level checkpoint resume and OOM auto-scaling."""
    exp_id = exp_spec["exp_id"]
    exp_dir = runs_dir / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(exp_dir / "exp_config.json", cfg)

    last_ckpt_path = exp_dir / "last_checkpoint.pth"
    best_ckpt_path = exp_dir / "best_model.pth"

    device = get_device()
    use_amp = (device.type == "cuda") and bool(hw_cfg.get("use_amp", True))
    patience = int(hw_cfg.get("early_stopping_patience", 7))
    min_batch = int(hw_cfg.get("min_batch_size", 4))
    max_oom_retries = int(hw_cfg.get("max_oom_retries", 2))
    preload_ram = bool(hw_cfg.get("preload_in_memory", True))
    num_workers = 0 if preload_ram else int(hw_cfg.get("num_workers", 0))
    pin_memory = bool(hw_cfg.get("pin_memory", True)) and (device.type == "cuda")

    batch_size = int(cfg["batch_size"])
    grad_accum = int(cfg["grad_accum_steps"])
    effective_target = batch_size * grad_accum
    oom_retries = 0

    img_dim = int(cfg["image_size"])
    target_size = (img_dim, img_dim)
    preprocess_mode = str(cfg["preprocess_mode"])
    aug_mode = str(cfg.get("aug_mode", "standard"))
    jpeg_range = tuple(cfg.get("jpeg_quality_range", [60, 95]))

    t_start = time.time()
    print("\n" + "=" * 80)
    print(f"[RUN] {exp_id} (Stage {exp_spec['stage']}) — {exp_spec.get('description', '')}")
    print(
        f"      Backbone={cfg['backbone']} | Size={img_dim}x{img_dim} | Preproc={preprocess_mode} | "
        f"Unfreeze={cfg['unfreeze_mode']}({cfg.get('unfreeze_fraction', 1.0)}) | Sched={cfg['scheduler']} | "
        f"Loss={cfg['loss_type']} | Aug={aug_mode}"
    )
    print("=" * 80)

    train_ds = TuningFundusDataset(
        train_df,
        target_size=target_size,
        preprocess_mode=preprocess_mode,
        transform=build_transforms(True, aug_mode=aug_mode, jpeg_quality_range=jpeg_range),
        preload_in_memory=preload_ram,
    )
    val_ds = TuningFundusDataset(
        val_df,
        target_size=target_size,
        preprocess_mode=preprocess_mode,
        transform=build_transforms(False),
        preload_in_memory=preload_ram,
    )
    test_ds = TuningFundusDataset(
        test_df,
        target_size=target_size,
        preprocess_mode=preprocess_mode,
        transform=build_transforms(False),
        preload_in_memory=preload_ram,
    )

    class_weights = compute_class_weights(train_df, num_classes=len(CLASSES_5))

    try:
        while True:
            model = None
            optimizer = None
            scheduler = None
            scaler = None
            try:
                seed_everything(seed)
                # Inspect resume checkpoint first so batch_size/grad_accum match saved run
                resume_payload = None
                if last_ckpt_path.exists():
                    resume_payload = torch.load(last_ckpt_path, map_location=device, weights_only=False)
                    if oom_retries == 0:
                        batch_size = int(resume_payload.get("batch_size", batch_size))
                        grad_accum = int(resume_payload.get("grad_accum_steps", grad_accum))
                        oom_retries = int(resume_payload.get("oom_retries", 0))

                train_loader = DataLoader(
                    train_ds,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                )
                val_loader = DataLoader(
                    val_ds,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                )

                total_epochs = int(cfg["total_epochs"])
                unfreeze_mode = str(cfg["unfreeze_mode"])
                freeze_epochs = (
                    min(int(cfg.get("freeze_epochs", 0)), max(0, total_epochs - 1))
                    if unfreeze_mode == "two_phase_full"
                    else 0
                )
                phase2_epochs = max(1, total_epochs - freeze_epochs)
                steps_per_epoch = max(1, math.ceil(len(train_loader) / float(grad_accum)))
                max_batch_sched_steps = phase2_epochs * steps_per_epoch

                model = build_model(
                    backbone_name=str(cfg["backbone"]),
                    num_classes=len(CLASSES_5),
                    pretrained=(resume_payload is None),
                ).to(device)
                set_head_dropout(model, list(cfg.get("head_dropout", [0.35, 0.25])))
                criterion = build_criterion(cfg, class_weights, device)
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

                start_epoch = 1
                best_val_f1 = -1.0
                best_val_acc = 0.0
                best_val_loss = float("inf")
                best_epoch = 0
                epochs_no_improve = 0
                history: List[dict] = []
                batch_sched_steps = 0

                if resume_payload is not None:
                    start_epoch = int(resume_payload["epoch"]) + 1
                    model.load_state_dict(resume_payload["model_state_dict"])
                    best_val_f1 = float(resume_payload.get("best_val_f1", -1.0))
                    best_val_acc = float(resume_payload.get("best_val_acc", 0.0))
                    best_val_loss = float(resume_payload.get("best_val_loss", float("inf")))
                    best_epoch = int(resume_payload.get("best_epoch", 0))
                    epochs_no_improve = int(resume_payload.get("epochs_no_improve", 0))
                    history = list(resume_payload.get("history", []))
                    batch_sched_steps = int(resume_payload.get("batch_sched_steps", 0))
                    if resume_payload.get("scaler_state_dict") and use_amp:
                        scaler.load_state_dict(resume_payload["scaler_state_dict"])
                    print(
                        f"[RESUME] Resuming {exp_id} from epoch {start_epoch}/{total_epochs} "
                        f"(best_val_f1={best_val_f1:.4f} @ epoch {best_epoch})"
                    )

                in_freeze = start_epoch <= freeze_epochs
                frozen_mods = apply_unfreeze_policy(
                    model, unfreeze_mode, float(cfg.get("unfreeze_fraction", 1.0)), in_freeze
                )
                active_phase_epochs = freeze_epochs if in_freeze else phase2_epochs
                optimizer, scheduler, is_batch_sched = build_optimizer_and_scheduler(
                    model, cfg, in_freeze, active_phase_epochs, steps_per_epoch
                )

                # Restore optimizer/scheduler state only if we did not just cross the Phase 1->2 boundary
                crossed_phase_boundary = (
                    resume_payload is not None
                    and freeze_epochs > 0
                    and start_epoch == (freeze_epochs + 1)
                )
                if resume_payload is not None and not crossed_phase_boundary:
                    if resume_payload.get("optimizer_state_dict"):
                        try:
                            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
                        except ValueError:
                            pass
                    if scheduler is not None and resume_payload.get("scheduler_state_dict"):
                        try:
                            scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
                        except Exception:
                            pass

                for epoch in range(start_epoch, total_epochs + 1):
                    # Phase 1 -> Phase 2 transition
                    if freeze_epochs > 0 and epoch == (freeze_epochs + 1) and epoch != start_epoch:
                        in_freeze = False
                        frozen_mods = apply_unfreeze_policy(
                            model, unfreeze_mode, float(cfg.get("unfreeze_fraction", 1.0)), False
                        )
                        optimizer, scheduler, is_batch_sched = build_optimizer_and_scheduler(
                            model, cfg, False, phase2_epochs, steps_per_epoch
                        )
                        batch_sched_steps = 0

                    ep_t0 = time.time()
                    tr_loss, tr_acc, tr_f1, batch_sched_steps = train_one_epoch_accum(
                        model=model,
                        frozen_modules=frozen_mods,
                        loader=train_loader,
                        criterion=criterion,
                        optimizer=optimizer,
                        scaler=scaler,
                        device=device,
                        use_amp=use_amp,
                        grad_accum_steps=grad_accum,
                        batch_scheduler=(scheduler if is_batch_sched else None),
                        max_batch_sched_steps=max_batch_sched_steps,
                        current_batch_sched_steps=batch_sched_steps,
                    )
                    va_loss, va_acc, va_f1 = validate_one_epoch(
                        model=model,
                        loader=val_loader,
                        criterion=criterion,
                        device=device,
                        use_amp=use_amp,
                    )

                    if scheduler is not None and not is_batch_sched and getattr(optimizer, "_step_count", 1) > 0:
                        scheduler.step()

                    cur_lrs = [round(pg["lr"], 7) for pg in optimizer.param_groups]
                    phase_tag = "freeze_head" if in_freeze else "finetune"
                    improved = va_f1 > (best_val_f1 + 1e-6)
                    if improved:
                        best_val_f1 = va_f1
                        best_val_acc = va_acc
                        best_val_loss = va_loss
                        best_epoch = epoch
                        epochs_no_improve = 0
                        torch.save(
                            {
                                "exp_id": exp_id,
                                "epoch": best_epoch,
                                "phase": phase_tag,
                                "backbone_name": str(cfg["backbone"]),
                                "num_classes": len(CLASSES_5),
                                "classes": CLASSES_5,
                                "model_state_dict": model.state_dict(),
                                "best_val_f1": best_val_f1,
                                "best_val_acc": best_val_acc,
                                "best_val_loss": best_val_loss,
                                "temperature": 1.0,
                                "use_tta": False,
                                "resolved_config": cfg,
                            },
                            best_ckpt_path,
                        )
                    else:
                        epochs_no_improve += 1

                    ep_sec = round(time.time() - ep_t0, 2)
                    history.append(
                        {
                            "epoch": epoch,
                            "phase": phase_tag,
                            "train_loss": round(tr_loss, 4),
                            "train_acc": round(tr_acc, 4),
                            "train_f1": round(tr_f1, 4),
                            "val_loss": round(va_loss, 4),
                            "val_acc": round(va_acc, 4),
                            "val_f1": round(va_f1, 4),
                            "lrs": cur_lrs,
                            "sec": ep_sec,
                        }
                    )
                    mark = " *BEST*" if improved else ""
                    print(
                        f"  [Ep {epoch:02d}/{total_epochs:02d} | {phase_tag:<11}] "
                        f"TrLoss={tr_loss:.4f} TrF1={tr_f1:.4f} | "
                        f"VaLoss={va_loss:.4f} VaAcc={va_acc:.4f} VaF1={va_f1:.4f} | "
                        f"bs={batch_size}x{grad_accum} ({ep_sec:.1f}s){mark}"
                    )

                    # Save resumable epoch checkpoint
                    torch.save(
                        {
                            "exp_id": exp_id,
                            "epoch": epoch,
                            "phase": phase_tag,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                            "scaler_state_dict": scaler.state_dict() if use_amp else None,
                            "best_val_f1": best_val_f1,
                            "best_val_acc": best_val_acc,
                            "best_val_loss": best_val_loss,
                            "best_epoch": best_epoch,
                            "epochs_no_improve": epochs_no_improve,
                            "batch_sched_steps": batch_sched_steps,
                            "batch_size": batch_size,
                            "grad_accum_steps": grad_accum,
                            "oom_retries": oom_retries,
                            "history": history,
                        },
                        last_ckpt_path,
                    )
                    state["experiments"][exp_id].update(
                        {
                            "status": "RUNNING",
                            "last_epoch": epoch,
                            "best_val_macro_f1": round(best_val_f1, 4),
                            "updated_at": now_iso(),
                        }
                    )
                    state["updated_at"] = now_iso()
                    atomic_write_json(state_path, state)

                    if stop_after_epoch is not None and epoch == int(stop_after_epoch) and epoch < total_epochs:
                        return {
                            "exp_id": exp_id,
                            "stage": exp_spec["stage"],
                            "status": "INTERRUPTED",
                            "last_epoch": epoch,
                        }

                    if not in_freeze and epochs_no_improve >= patience:
                        print(f"  [EARLY STOP] No val_macro_f1 improvement for {patience} epochs.")
                        break

                save_experiment_curves(
                    history,
                    best_epoch=best_epoch,
                    out_png=exp_dir / "training_curves.png",
                    title=f"{exp_id} ({cfg['backbone']} | {img_dim}x{img_dim} | {preprocess_mode})",
                )

                # Evaluate best saved checkpoint on Val (for logits cache) and Test split
                best_blob = torch.load(best_ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(best_blob["model_state_dict"])
                model.eval()

                test_loader = DataLoader(
                    test_ds,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                )
                val_logits, val_labels = collect_logits(model, val_loader, device, use_amp, use_tta=False)
                test_logits, test_labels = collect_logits(model, test_loader, device, use_amp, use_tta=False)
                test_probs = logits_to_probs(test_logits, temperature=1.0)
                eval_metrics = evaluate_predictions_comprehensive(test_labels, test_probs)
                latency_ms = measure_inference_latency_ms(model, target_size, device, use_amp, use_tta=False)
                size_mb = round(best_ckpt_path.stat().st_size / (1024 * 1024), 2)

                np.savez_compressed(
                    exp_dir / "test_predictions.npz",
                    val_logits=val_logits,
                    val_labels=val_labels,
                    test_logits=test_logits,
                    y_true=test_labels,
                    y_pred=eval_metrics["y_pred"],
                    y_probs=test_probs,
                )

                duration_sec = round(time.time() - t_start, 1)
                result_summary = {
                    "exp_id": exp_id,
                    "stage": exp_spec["stage"],
                    "status": "COMPLETED",
                    "backbone": cfg["backbone"],
                    "image_size": img_dim,
                    "preprocess_mode": preprocess_mode,
                    "unfreeze_mode": cfg["unfreeze_mode"],
                    "unfreeze_fraction": cfg.get("unfreeze_fraction", 1.0),
                    "scheduler": cfg["scheduler"],
                    "backbone_lr": cfg["backbone_lr"],
                    "head_lr": cfg["head_lr"],
                    "loss_type": cfg["loss_type"],
                    "label_smoothing": cfg.get("label_smoothing", 0.0),
                    "weight_decay": cfg["weight_decay"],
                    "aug_mode": aug_mode,
                    "use_tta": False,
                    "temperature": 1.0,
                    "batch_size": batch_size,
                    "grad_accum_steps": grad_accum,
                    "oom_retries": oom_retries,
                    "best_epoch": best_epoch,
                    "val_loss": round(best_val_loss, 4),
                    "val_acc": round(best_val_acc, 4),
                    "val_macro_f1": round(best_val_f1, 4),
                    "test_acc": eval_metrics["test_acc"],
                    "test_macro_f1": eval_metrics["test_macro_f1"],
                    "eye_4class_acc_pct": eval_metrics["eye_4class_acc_pct"],
                    "recall_cataract": round(eval_metrics["recall_per_class"]["cataract"], 4),
                    "recall_diabetic_retinopathy": round(
                        eval_metrics["recall_per_class"]["diabetic_retinopathy"], 4
                    ),
                    "recall_glaucoma": round(eval_metrics["recall_per_class"]["glaucoma"], 4),
                    "recall_non_fundus": round(eval_metrics["recall_per_class"]["non_fundus"], 4),
                    "recall_normal": round(eval_metrics["recall_per_class"]["normal"], 4),
                    "l2_ood_rejection_pct": eval_metrics["l2_ood_rejection_pct"],
                    "ood_rejection_90_pct": eval_metrics["ood_rejection_90_pct"],
                    "eye_conf_90_acc_pct": eval_metrics["eye_conf_90_acc_pct"],
                    "eye_conf_90_cov_pct": eval_metrics["eye_conf_90_cov_pct"],
                    "test_ece": eval_metrics["test_ece"],
                    "model_size_mb": size_mb,
                    "latency_ms": latency_ms,
                    "duration_sec": duration_sec,
                    "source_checkpoint": str(best_ckpt_path.relative_to(PROJECT_ROOT)),
                    "updated_at": now_iso(),
                }
                print(
                    f"[DONE] {exp_id} -> ValF1={result_summary['val_macro_f1']:.4f} | "
                    f"TestAcc={result_summary['test_acc']*100:.2f}% | "
                    f"TestF1={result_summary['test_macro_f1']*100:.2f}% | "
                    f"OOD@90={result_summary['ood_rejection_90_pct']:.2f}% | "
                    f"ECE={result_summary['test_ece']:.4f} | Lat={latency_ms:.2f}ms"
                )
                return result_summary

            except torch.cuda.OutOfMemoryError as oom_exc:
                del model, optimizer, scheduler, scaler
                cleanup_cuda_memory()
                if oom_retries >= max_oom_retries or batch_size <= min_batch:
                    raise RuntimeError(
                        f"CUDA OOM persisted after {oom_retries} retries at batch_size={batch_size}."
                    ) from oom_exc
                oom_retries += 1
                new_bs = max(min_batch, batch_size // 2)
                grad_accum = max(1, math.ceil(effective_target / float(new_bs)))
                print(
                    f"[OOM RECOVERY #{oom_retries}] Caught CUDA OutOfMemoryError! "
                    f"Reducing batch_size {batch_size} -> {new_bs}, increasing grad_accum_steps -> {grad_accum}."
                )
                batch_size = new_bs
                if last_ckpt_path.exists():
                    # Remove partial checkpoint tied to old optimizer/scheduler step counts before retrying
                    last_ckpt_path.unlink()
            finally:
                del model, optimizer, scheduler, scaler
                cleanup_cuda_memory()
    finally:
        del train_ds, val_ds, test_ds
        cleanup_cuda_memory()


# ==============================================================================
# Stage 4 Post-Processing Evaluation (TTA & Temperature Scaling, No Retraining)
# ==============================================================================
def execute_stage4_postprocessing(
    exp_spec: dict,
    cfg: dict,
    donor_exp_id: str,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hw_cfg: dict,
    runs_dir: Path,
    state: dict,
) -> Dict[str, Any]:
    """Evaluate 5-View TTA and/or Validation Temperature Scaling on Stage 1-3 Winner."""
    exp_id = exp_spec["exp_id"]
    exp_dir = runs_dir / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    donor_dir = runs_dir / donor_exp_id
    donor_ckpt = donor_dir / "best_model.pth"
    if not donor_ckpt.exists():
        raise FileNotFoundError(f"Stage 4 requires donor checkpoint from {donor_exp_id}: {donor_ckpt}")

    t0 = time.time()
    device = get_device()
    use_amp = (device.type == "cuda") and bool(hw_cfg.get("use_amp", True))
    preload_ram = bool(hw_cfg.get("preload_in_memory", True))
    pin_memory = bool(hw_cfg.get("pin_memory", True)) and (device.type == "cuda")

    img_dim = int(cfg["image_size"])
    target_size = (img_dim, img_dim)
    preprocess_mode = str(cfg["preprocess_mode"])
    batch_size = int(cfg.get("batch_size", 32))

    # Decide TTA mode (`auto_best` compares `S4_tta_eval` vs donor non-TTA on val_macro_f1)
    tta_setting = cfg.get("use_tta", False)
    if tta_setting == "auto_best":
        donor_val_f1 = float(
            state["experiments"].get(donor_exp_id, {}).get("metrics", {}).get("val_macro_f1", 0.0)
        )
        tta_val_f1 = float(
            state["experiments"].get("S4_tta_eval", {}).get("metrics", {}).get("val_macro_f1", -1.0)
        )
        use_tta = tta_val_f1 >= donor_val_f1
    else:
        use_tta = bool(tta_setting)

    use_temp = bool(cfg.get("use_temp_scaling", False))
    cfg["use_tta"] = use_tta
    atomic_write_json(exp_dir / "exp_config.json", cfg)

    print("\n" + "=" * 80)
    print(
        f"[STAGE 4 EVAL] {exp_id} on donor={donor_exp_id} | "
        f"use_tta={use_tta} | use_temp_scaling={use_temp}"
    )
    print("=" * 80)

    val_ds = TuningFundusDataset(
        val_df, target_size, preprocess_mode, build_transforms(False), preload_in_memory=preload_ram
    )
    test_ds = TuningFundusDataset(
        test_df, target_size, preprocess_mode, build_transforms(False), preload_in_memory=preload_ram
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory)

    model = None
    try:
        blob = torch.load(donor_ckpt, map_location=device, weights_only=False)
        model = build_model(
            backbone_name=str(blob.get("backbone_name", cfg["backbone"])),
            num_classes=len(CLASSES_5),
            pretrained=False,
        ).to(device)
        model.load_state_dict(blob["model_state_dict"])
        model.eval()

        val_logits, val_labels = collect_logits(model, val_loader, device, use_amp, use_tta=use_tta)
        test_logits, test_labels = collect_logits(model, test_loader, device, use_amp, use_tta=use_tta)

        temperature = fit_temperature_scaling(val_logits, val_labels) if use_temp else 1.0
        val_probs = logits_to_probs(val_logits, temperature=temperature)
        val_preds = np.argmax(val_probs, axis=1)
        val_acc = float(accuracy_score(val_labels, val_preds))
        val_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        val_loss = float(
            F.cross_entropy(
                torch.tensor(val_logits / temperature, dtype=torch.float32),
                torch.tensor(val_labels, dtype=torch.long),
            ).item()
        )
        val_ece_before = compute_ece(val_labels, logits_to_probs(val_logits, 1.0))
        val_ece_after = compute_ece(val_labels, val_probs)

        test_probs = logits_to_probs(test_logits, temperature=temperature)
        eval_metrics = evaluate_predictions_comprehensive(test_labels, test_probs)
        latency_ms = measure_inference_latency_ms(model, target_size, device, use_amp, use_tta=use_tta)
        size_mb = round(donor_ckpt.stat().st_size / (1024 * 1024), 2)

        np.savez_compressed(
            exp_dir / "test_predictions.npz",
            val_logits=val_logits,
            val_labels=val_labels,
            test_logits=test_logits,
            y_true=test_labels,
            y_pred=eval_metrics["y_pred"],
            y_probs=test_probs,
            temperature=temperature,
            use_tta=use_tta,
        )

        duration_sec = round(time.time() - t0, 1)
        summary = {
            "exp_id": exp_id,
            "stage": exp_spec["stage"],
            "status": "COMPLETED",
            "backbone": cfg["backbone"],
            "image_size": img_dim,
            "preprocess_mode": preprocess_mode,
            "unfreeze_mode": cfg["unfreeze_mode"],
            "unfreeze_fraction": cfg.get("unfreeze_fraction", 1.0),
            "scheduler": cfg["scheduler"],
            "backbone_lr": cfg["backbone_lr"],
            "head_lr": cfg["head_lr"],
            "loss_type": cfg["loss_type"],
            "label_smoothing": cfg.get("label_smoothing", 0.0),
            "weight_decay": cfg["weight_decay"],
            "aug_mode": cfg["aug_mode"],
            "use_tta": use_tta,
            "temperature": temperature,
            "batch_size": batch_size,
            "grad_accum_steps": cfg.get("grad_accum_steps", 1),
            "oom_retries": 0,
            "best_epoch": int(blob.get("epoch", 0)),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "test_acc": eval_metrics["test_acc"],
            "test_macro_f1": eval_metrics["test_macro_f1"],
            "eye_4class_acc_pct": eval_metrics["eye_4class_acc_pct"],
            "recall_cataract": round(eval_metrics["recall_per_class"]["cataract"], 4),
            "recall_diabetic_retinopathy": round(
                eval_metrics["recall_per_class"]["diabetic_retinopathy"], 4
            ),
            "recall_glaucoma": round(eval_metrics["recall_per_class"]["glaucoma"], 4),
            "recall_non_fundus": round(eval_metrics["recall_per_class"]["non_fundus"], 4),
            "recall_normal": round(eval_metrics["recall_per_class"]["normal"], 4),
            "l2_ood_rejection_pct": eval_metrics["l2_ood_rejection_pct"],
            "ood_rejection_90_pct": eval_metrics["ood_rejection_90_pct"],
            "eye_conf_90_acc_pct": eval_metrics["eye_conf_90_acc_pct"],
            "eye_conf_90_cov_pct": eval_metrics["eye_conf_90_cov_pct"],
            "test_ece": eval_metrics["test_ece"],
            "model_size_mb": size_mb,
            "latency_ms": latency_ms,
            "duration_sec": duration_sec,
            "source_checkpoint": str(donor_ckpt.relative_to(PROJECT_ROOT)),
            "updated_at": now_iso(),
        }
        print(
            f"[STAGE 4 DONE] {exp_id} -> T={temperature:.4f} (ValECE {val_ece_before:.4f}->{val_ece_after:.4f}) | "
            f"TestAcc={summary['test_acc']*100:.2f}% | TestF1={summary['test_macro_f1']*100:.2f}% | "
            f"TestECE={summary['test_ece']:.4f} | OOD@90={summary['ood_rejection_90_pct']:.2f}%"
        )
        return summary
    finally:
        del model, val_ds, test_ds
        cleanup_cuda_memory()


# ==============================================================================
# Stage 5 Final Summary & McNemar Report (`outputs/tuning_summary.md`)
# ==============================================================================
def generate_tuning_summary_markdown(
    state: dict,
    runs_dir: Path,
    summary_md_path: Path,
    stage_exp_ids: Dict[int, List[str]],
) -> Optional[Path]:
    """Build `outputs/tuning_summary.md` comparing the SINGLE Stage 1-3 MobileNetV2 Winner vs ResNet-50."""
    mnv2_best = select_mobilenetv2_winner(state, stage_exp_ids, allow_partial=True)
    r50_best = pick_best_experiment(stage_exp_ids.get(5, []), state)
    if mnv2_best is None and r50_best is None:
        return None

    lines = [
        "# AI Sentinel (Iris Vision) — 5-Stage Hyperparameter Tuning & Fair Benchmark Report",
        "",
        f"- **Generated At**: `{now_iso()}`",
        "- **Domain**: 100% Retinal Fundus 5-Class (`cataract`, `diabetic_retinopathy`, `glaucoma`, `non_fundus`, `normal`)",
        "- **Production Guardrail**: Non-destructive isolation (`models/*` and `app/main.py` untouched).",
        "",
        "## 1. Staged Ablation Progression",
        "",
        "| Exp ID | Stage | Donor | Backbone | Res | Preproc | Val Macro-F1 | Test Acc | Test Macro-F1 | OOD Rej @90% | Test ECE | Size (MB) | Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s in sorted(stage_exp_ids.keys()):
        for eid in stage_exp_ids[s]:
            info = state["experiments"].get(eid, {})
            if info.get("status") != "COMPLETED" or not info.get("metrics"):
                continue
            m = info["metrics"]
            donor_cell = f"`{info['donor_exp_id']}`" if info.get("donor_exp_id") else "—"
            tta_tag = "+TTA" if m.get("use_tta") else ""
            t_tag = f" (T={m.get('temperature', 1.0):.2f})" if float(m.get("temperature", 1.0)) != 1.0 else ""
            lines.append(
                f"| `{eid}` | S{s} | {donor_cell} | `{m['backbone']}` | {m['image_size']} | `{m['preprocess_mode']}`{tta_tag}{t_tag} | "
                f"{m['val_macro_f1']*100:.2f}% | {m['test_acc']*100:.2f}% | {m['test_macro_f1']*100:.2f}% | "
                f"{m['ood_rejection_90_pct']:.2f}% | {m['test_ece']:.4f} | {m['model_size_mb']:.2f} | {m['latency_ms']:.2f} |"
            )

    if mnv2_best is not None and r50_best is not None:
        mm = mnv2_best["metrics"]
        rm = r50_best["metrics"]
        mc = mnv2_best.get("resolved_config", {})
        rc = r50_best.get("resolved_config", {})

        # Load test predictions for paired Exact McNemar test AND symmetric Temperature Scaling
        mcnemar_line = "N/A"
        mnv2_npz = runs_dir / mnv2_best["exp_id"] / "test_predictions.npz"
        r50_npz = runs_dir / r50_best["exp_id"] / "test_predictions.npz"
        mcnemar_res = None
        mnv2_t: Optional[float] = None
        r50_t: Optional[float] = None
        mnv2_cal_metrics: Optional[Dict[str, Any]] = None
        r50_cal_metrics: Optional[Dict[str, Any]] = None

        if mnv2_npz.exists() and r50_npz.exists():
            d_a = np.load(mnv2_npz)
            d_b = np.load(r50_npz)
            if np.array_equal(d_a["y_true"], d_b["y_true"]):
                mnv2_t = fit_temperature_scaling(d_a["val_logits"], d_a["val_labels"])
                mnv2_cal_probs = logits_to_probs(d_a["test_logits"], temperature=mnv2_t)
                mnv2_cal_metrics = evaluate_predictions_comprehensive(d_a["y_true"], mnv2_cal_probs)

                r50_t = fit_temperature_scaling(d_b["val_logits"], d_b["val_labels"])
                r50_cal_probs = logits_to_probs(d_b["test_logits"], temperature=r50_t)
                r50_cal_metrics = evaluate_predictions_comprehensive(d_b["y_true"], r50_cal_probs)

                mcnemar_res = mcnemar_exact_test(d_a["y_true"], d_a["y_pred"], d_b["y_pred"])
                sig_txt = (
                    "Statistically Significant (p < 0.05)"
                    if mcnemar_res["p_value"] < 0.05
                    else "Not Statistically Significant (p >= 0.05)"
                )
                mcnemar_line = (
                    f"p = {mcnemar_res['p_value']:.4f} ({sig_txt}; "
                    f"MobileNetV2-only={mcnemar_res['a_only_correct']}, ResNet50-only={mcnemar_res['b_only_correct']})"
                )

        m_cfg_summary = (
            f"`{mc.get('unfreeze_mode')}({mc.get('unfreeze_fraction')})` / "
            f"`{mc.get('scheduler')}` / `{mc.get('loss_type')}` / `{mc.get('aug_mode')}`"
        )
        r_cfg_summary = (
            f"`{rc.get('unfreeze_mode')}({rc.get('unfreeze_fraction')})` / "
            f"`{rc.get('scheduler')}` / `{rc.get('loss_type')}` / `{rc.get('aug_mode')}`"
        )

        lines += [
            "",
            "## 2. Head-to-Head Fair Benchmark: MobileNetV2 Winner vs ResNet-50 Winner",
            "",
            f"| Metric | MobileNetV2 (`{mnv2_best['exp_id']}`) | ResNet-50 (`{r50_best['exp_id']}`) |",
            "| :--- | :---: | :---: |",
            f"| Config Source / Donor | `{mnv2_best['exp_id']}` (Stage {mnv2_best.get('stage', mm.get('stage', '?'))} Winner) | `{r50_best.get('donor_exp_id')}` |",
            f"| Resolution & Preprocessing | `{mm['image_size']}x{mm['image_size']}` + `{mm['preprocess_mode']}` | `{rm['image_size']}x{rm['image_size']}` + `{rm['preprocess_mode']}` |",
            f"| Unfreeze / Sched / Loss / Aug | {m_cfg_summary} | {r_cfg_summary} |",
            f"| **5-Class Test Accuracy (Raw, T=1.0)** | **{mm['test_acc']*100:.2f}%** | **{rm['test_acc']*100:.2f}%** |",
            f"| **5-Class Test Macro-F1 (Raw, T=1.0)** | **{mm['test_macro_f1']*100:.2f}%** | **{rm['test_macro_f1']*100:.2f}%** |",
            f"| 4-Class Ocular Accuracy (Renorm, Raw) | {mm['eye_4class_acc_pct']:.2f}% | {rm['eye_4class_acc_pct']:.2f}% |",
            f"| Recall `cataract` | {mm['recall_cataract']*100:.2f}% | {rm['recall_cataract']*100:.2f}% |",
            f"| Recall `diabetic_retinopathy` | {mm['recall_diabetic_retinopathy']*100:.2f}% | {rm['recall_diabetic_retinopathy']*100:.2f}% |",
            f"| Recall `glaucoma` | {mm['recall_glaucoma']*100:.2f}% | {rm['recall_glaucoma']*100:.2f}% |",
            f"| Recall `non_fundus` (OOD) | {mm['recall_non_fundus']*100:.2f}% | {rm['recall_non_fundus']*100:.2f}% |",
            f"| Recall `normal` | {mm['recall_normal']*100:.2f}% | {rm['recall_normal']*100:.2f}% |",
            f"| Layer-2 OOD Rejection Rate (Raw, T=1.0) | {mm['l2_ood_rejection_pct']:.2f}% | {rm['l2_ood_rejection_pct']:.2f}% |",
            f"| **OOD Safe Rejection Rate @ 90% Threshold (Raw, T=1.0)** | **{mm['ood_rejection_90_pct']:.2f}%** | **{rm['ood_rejection_90_pct']:.2f}%** |",
            f"| Confident Valid Eye Acc @ >=90% (Coverage, Raw) | {mm['eye_conf_90_acc_pct']:.2f}% ({mm['eye_conf_90_cov_pct']:.1f}%) | {rm['eye_conf_90_acc_pct']:.2f}% ({rm['eye_conf_90_cov_pct']:.1f}%) |",
            f"| Expected Calibration Error — ECE (Raw, T=1.0) | {mm['test_ece']:.4f} | {rm['test_ece']:.4f} |",
        ]

        if mnv2_cal_metrics is not None and r50_cal_metrics is not None:
            lines += [
                f"| Optimal Validation Temperature (`T_opt`) | `{mnv2_t:.4f}` | `{r50_t:.4f}` |",
                f"| **Post-Temp-Scaling ECE** | **{mnv2_cal_metrics['test_ece']:.4f}** | **{r50_cal_metrics['test_ece']:.4f}** |",
                f"| Post-Temp-Scaling Layer-2 OOD Rejection Rate | {mnv2_cal_metrics['l2_ood_rejection_pct']:.2f}% | {r50_cal_metrics['l2_ood_rejection_pct']:.2f}% |",
                f"| **Post-Temp-Scaling OOD Safe Rejection @ 90%** | **{mnv2_cal_metrics['ood_rejection_90_pct']:.2f}%** | **{r50_cal_metrics['ood_rejection_90_pct']:.2f}%** |",
                f"| Post-Temp-Scaling Confident Eye Acc @ >=90% (Coverage) | {mnv2_cal_metrics['eye_conf_90_acc_pct']:.2f}% ({mnv2_cal_metrics['eye_conf_90_cov_pct']:.1f}%) | {r50_cal_metrics['eye_conf_90_acc_pct']:.2f}% ({r50_cal_metrics['eye_conf_90_cov_pct']:.1f}%) |",
            ]

        lines += [
            f"| Checkpoint File Size (MB) | {mm['model_size_mb']:.2f} MB | {rm['model_size_mb']:.2f} MB |",
            f"| Mean Inference Latency (batch=1) | {mm['latency_ms']:.2f} ms | {rm['latency_ms']:.2f} ms |",
            "",
            "### Paired Exact McNemar Test (Raw Base Predictions)",
            f"- **Result**: {mcnemar_line}",
            "",
            "## 3. Non-Destructive Deployment Recommendation",
        ]

        f1_gap = (rm["test_macro_f1"] - mm["test_macro_f1"]) * 100.0
        not_sig = (mcnemar_res is None) or (mcnemar_res["p_value"] >= 0.05)
        if f1_gap <= 1.5 and not_sig:
            rec = (
                f"**Recommended Production Candidate: MobileNetV2 (`{mnv2_best['exp_id']}`)** — "
                f"achieves `{mm['test_macro_f1']*100:.2f}%` Macro-F1 with `{mm['model_size_mb']:.1f} MB` footprint "
                f"(~9x smaller than ResNet-50 `{rm['model_size_mb']:.1f} MB`), `{mm['ood_rejection_90_pct']:.2f}%` "
                f"OOD rejection at the 90% threshold, and no statistically significant accuracy deficit on McNemar's test."
            )
        elif rm["test_macro_f1"] > mm["test_macro_f1"]:
            rec = (
                f"**Highest Accuracy Candidate: ResNet-50 (`{r50_best['exp_id']}`)** (`+{f1_gap:.2f}%` Macro-F1 over MobileNetV2), "
                f"while **MobileNetV2 (`{mnv2_best['exp_id']}`)** remains recommended for CPU/cloud-constrained deployment (Railway)."
            )
        else:
            rec = (
                f"**Recommended Production Candidate: MobileNetV2 (`{mnv2_best['exp_id']}`)** — "
                f"outperforms or matches ResNet-50 on Macro-F1 while being ~9x smaller and faster."
            )

        lines += [
            f"- {rec}",
            f"- **Candidate Checkpoint Path**: `{mm['source_checkpoint']}` (kept isolated; **not** auto-promoted to `models/`).",
        ]

    summary_md_path.parent.mkdir(parents=True, exist_ok=True)
    summary_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[REPORT] Saved final tuning summary report to: {summary_md_path}")
    return summary_md_path


# ==============================================================================
# CLI Orchestrator
# ==============================================================================
def build_stratified_subset(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Sample a small deterministic per-class subset for `--dry-run` smoke verification."""
    parts = []
    for _, grp in df.groupby("class_name"):
        parts.append(grp.sample(n=min(per_class, len(grp)), random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable 5-Stage Hyperparameter Tuning Runner for AI Sentinel."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        help="Stage number to run ('1'..'5') or 'all' (default: 'all').",
    )
    parser.add_argument(
        "--exp-id",
        type=str,
        default=None,
        help="Optional single experiment ID to execute.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip COMPLETED runs and resume interrupted RUNNING checkpoints (default: True).",
    )
    parser.add_argument(
        "--force-restart",
        action="store_true",
        help="Ignore COMPLETED status for targeted experiments and re-run them from scratch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Smoke-test mode: 1 epoch on a small stratified subset in isolated `dry_run/` folder.",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Optional epoch cap override (useful for smoke/resume testing).",
    )
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
        help="Simulate interruption after saving epoch N checkpoint (for testing auto-resume).",
    )
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--results-csv", type=Path, default=None)
    parser.add_argument("--summary-md", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        master_cfg = json.load(f)

    seed = int(master_cfg.get("seed", SEED))
    seed_everything(seed)

    # Isolate `--dry-run` artifacts so real `experiments/tuning_runs/state.json` is never polluted
    if args.dry_run:
        runs_dir = args.runs_dir or (DEFAULT_RUNS_DIR / "dry_run")
        results_csv = args.results_csv or (runs_dir / "tuning_results_dry_run.csv")
        summary_md = args.summary_md or (runs_dir / "tuning_summary_dry_run.md")
    else:
        runs_dir = args.runs_dir or DEFAULT_RUNS_DIR
        results_csv = args.results_csv or DEFAULT_RESULTS_CSV
        summary_md = args.summary_md or DEFAULT_SUMMARY_MD

    runs_dir.mkdir(parents=True, exist_ok=True)
    state_path = runs_dir / "state.json"

    all_exp_specs: List[dict] = []
    stage_exp_ids: Dict[int, List[str]] = {}
    for st in master_cfg["stages"]:
        s_num = int(st["stage"])
        stage_exp_ids[s_num] = [e["exp_id"] for e in st["experiments"]]
        all_exp_specs.extend(st["experiments"])

    state = load_or_init_state(state_path, all_exp_specs)

    # Filter target experiments
    target_stages = (
        set(stage_exp_ids.keys())
        if args.stage.lower() == "all"
        else {int(s.strip()) for s in args.stage.split(",") if s.strip()}
    )
    selected_specs = [
        spec
        for spec in all_exp_specs
        if int(spec["stage"]) in target_stages
        and (args.exp_id is None or spec["exp_id"] == args.exp_id)
    ]
    if not selected_specs:
        raise ValueError(f"No matching experiments found for --stage={args.stage} --exp-id={args.exp_id}")

    # Load identical leak-free 5-class splits once
    train_df, val_df, test_df = get_5class_split_dataframes(
        dataset_dir=DATASET_DIR,
        balance_train=True,
        seed=seed,
    )
    if args.dry_run:
        train_df = build_stratified_subset(train_df, per_class=8, seed=seed)
        val_df = build_stratified_subset(val_df, per_class=4, seed=seed)
        test_df = build_stratified_subset(test_df, per_class=4, seed=seed)
        print(
            f"[DRY-RUN] Stratified subset loaded: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )
    else:
        print(
            f"[DATA] Full 5-class splits loaded (seed={seed}): "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    defaults = copy.deepcopy(master_cfg["defaults"])
    hw_cfg = copy.deepcopy(master_cfg["hardware"])
    eff_batch = int(hw_cfg.get("effective_batch_size", 32))

    if args.dry_run and args.max_epochs is None:
        defaults["total_epochs"] = 1
        defaults["freeze_epochs"] = 0
    elif args.max_epochs is not None:
        defaults["total_epochs"] = int(args.max_epochs)

    for spec in selected_specs:
        eid = spec["exp_id"]
        exp_state = state["experiments"][eid]

        # Enforce strict upstream prerequisite completion when resolving concrete config
        resolved_cfg, donor_id = resolve_experiment_config(
            spec,
            defaults,
            state,
            stage_exp_ids,
            effective_batch_target=eff_batch,
            allow_partial_prereqs=False,
        )
        if args.dry_run and args.max_epochs is None:
            resolved_cfg["total_epochs"] = 1
            resolved_cfg["freeze_epochs"] = 0
        elif args.max_epochs is not None:
            resolved_cfg["total_epochs"] = int(args.max_epochs)

        donor_updated_at = (
            state["experiments"].get(donor_id, {}).get("updated_at") if donor_id else None
        )

        if not args.force_restart and exp_state.get("status") == "COMPLETED":
            is_stale, stale_reason = is_completed_experiment_stale(
                spec, exp_state, resolved_cfg, donor_id, state
            )
            if not is_stale:
                print(
                    f"[SKIP] {eid} is already COMPLETED "
                    f"(val_macro_f1={exp_state.get('best_val_macro_f1')}, donor={donor_id or 'none'})."
                )
                continue
            print(f"[RESTART-STALE] {eid} invalidated because {stale_reason}. Re-running...")
            last_p = runs_dir / eid / "last_checkpoint.pth"
            if last_p.exists():
                last_p.unlink()
            exp_state["status"] = "PENDING"
            exp_state["last_epoch"] = 0

        if args.force_restart:
            last_p = runs_dir / eid / "last_checkpoint.pth"
            if last_p.exists():
                last_p.unlink()
            exp_state["status"] = "PENDING"
            exp_state["last_epoch"] = 0

        if donor_id:
            print(
                f"[INHERIT] {eid} <- donor={donor_id} "
                f"(size={resolved_cfg['image_size']}, preproc={resolved_cfg['preprocess_mode']}, "
                f"unfreeze={resolved_cfg['unfreeze_mode']}@{resolved_cfg.get('unfreeze_fraction')}, "
                f"sched={resolved_cfg['scheduler']}, loss={resolved_cfg['loss_type']}, aug={resolved_cfg['aug_mode']})"
            )

        exp_state["status"] = "RUNNING"
        exp_state["resolved_config"] = resolved_cfg
        exp_state["donor_exp_id"] = donor_id
        exp_state["donor_updated_at"] = donor_updated_at
        exp_state["updated_at"] = now_iso()
        atomic_write_json(state_path, state)

        try:
            if spec.get("eval_only", False):
                if donor_id is None:
                    raise RuntimeError(f"Stage 4 experiment '{eid}' found no completed Stage 1-3 winner.")
                metrics_row = execute_stage4_postprocessing(
                    spec, resolved_cfg, donor_id, val_df, test_df, hw_cfg, runs_dir, state
                )
            else:
                metrics_row = execute_training_experiment(
                    spec,
                    resolved_cfg,
                    train_df,
                    val_df,
                    test_df,
                    hw_cfg,
                    runs_dir,
                    state,
                    state_path,
                    seed,
                    stop_after_epoch=args.stop_after_epoch,
                )

            if metrics_row.get("status") == "INTERRUPTED":
                print(
                    f"[SIMULATED INTERRUPT] Stopped {eid} after epoch {metrics_row['last_epoch']} "
                    "leaving status=RUNNING and last_checkpoint.pth intact."
                )
                return

            metrics_row["donor_exp_id"] = donor_id or ""
            # Persist any OOM-recovered batch_size / grad_accum_steps in resolved_config
            resolved_cfg["batch_size"] = metrics_row["batch_size"]
            resolved_cfg["grad_accum_steps"] = metrics_row["grad_accum_steps"]

            exp_state.update(
                {
                    "status": "COMPLETED",
                    "best_val_macro_f1": metrics_row["val_macro_f1"],
                    "metrics": metrics_row,
                    "resolved_config": resolved_cfg,
                    "donor_exp_id": donor_id,
                    "donor_updated_at": donor_updated_at,
                    "updated_at": now_iso(),
                }
            )
            # Record current stage winner after each completed run
            s_num = int(spec["stage"])
            st_winner = pick_best_experiment(stage_exp_ids[s_num], state)
            if st_winner is not None:
                state["stage_winners"][str(s_num)] = {
                    "exp_id": st_winner["exp_id"],
                    "val_macro_f1": st_winner["metrics"]["val_macro_f1"],
                }
            mnv2_overall = select_mobilenetv2_winner(state, stage_exp_ids, allow_partial=True)
            if mnv2_overall is not None:
                state["stage_winners"]["mobilenetv2_s1_s3_winner"] = {
                    "exp_id": mnv2_overall["exp_id"],
                    "val_macro_f1": mnv2_overall["metrics"]["val_macro_f1"],
                }

            state["updated_at"] = now_iso()
            atomic_write_json(state_path, state)
            upsert_results_csv(results_csv, metrics_row)

        except Exception as exc:
            exp_state.update(
                {
                    "status": "FAILED",
                    "error": str(exc),
                    "updated_at": now_iso(),
                }
            )
            state["updated_at"] = now_iso()
            atomic_write_json(state_path, state)
            upsert_results_csv(
                results_csv,
                {
                    "exp_id": eid,
                    "stage": spec["stage"],
                    "status": "FAILED",
                    "backbone": resolved_cfg.get("backbone", ""),
                    "image_size": resolved_cfg.get("image_size", ""),
                    "preprocess_mode": resolved_cfg.get("preprocess_mode", ""),
                    "updated_at": now_iso(),
                },
            )
            print(f"[ERROR] Experiment {eid} FAILED: {exc}")
            raise

    generate_tuning_summary_markdown(state, runs_dir, summary_md, stage_exp_ids)


if __name__ == "__main__":
    main()
