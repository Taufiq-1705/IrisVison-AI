"""Bundle Layer-1 Binary Gatekeeper and Layer-2 5-Class Classifier into a single .pth file.

Usage:
    python src/bundle_models.py
    python src/bundle_models.py --output deploy_railway/ai_sentinel_bundle.pth
"""

import argparse
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLASSES,
    CLASSES_5,
    CONFIDENCE_THRESHOLD,
    GATEKEEPER_BEST_PATH,
    GATEKEEPER_CLASSES,
    GATEKEEPER_CONFIG_JSON,
    GATEKEEPER_EYE_THRESHOLD,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    L2_NON_FUNDUS_THRESHOLD,
    MODEL_5CLASS_PATH,
    MODEL_CONFIG_JSON,
)
from src.model import build_model

DEFAULT_BUNDLE_OUTPUT = PROJECT_ROOT / "deploy_railway" / "ai_sentinel_bundle.pth"


def create_model_bundle(
    gatekeeper_ckpt_path: Path = GATEKEEPER_BEST_PATH,
    gatekeeper_cfg_path: Path = GATEKEEPER_CONFIG_JSON,
    main_ckpt_path: Path = MODEL_5CLASS_PATH,
    main_cfg_path: Path = MODEL_CONFIG_JSON,
    output_path: Path = DEFAULT_BUNDLE_OUTPUT,
    verify: bool = True,
) -> Path:
    """Combine Gatekeeper and 5-class diagnostic checkpoints + configs into one .pth file."""
    if not gatekeeper_ckpt_path.exists():
        raise FileNotFoundError(f"Gatekeeper checkpoint not found: {gatekeeper_ckpt_path}")
    if not main_ckpt_path.exists():
        raise FileNotFoundError(f"Main 5-class checkpoint not found: {main_ckpt_path}")

    gk_ckpt = torch.load(gatekeeper_ckpt_path, map_location="cpu", weights_only=False)
    main_ckpt = torch.load(main_ckpt_path, map_location="cpu", weights_only=False)

    gk_cfg = {}
    if gatekeeper_cfg_path.exists():
        with open(gatekeeper_cfg_path, "r", encoding="utf-8") as f:
            gk_cfg = json.load(f)

    main_cfg = {}
    if main_cfg_path.exists():
        with open(main_cfg_path, "r", encoding="utf-8") as f:
            main_cfg = json.load(f)

    gk_backbone = gk_ckpt.get("backbone_name", gk_cfg.get("backbone", "mobilenet_v2"))
    gk_num_classes = int(gk_ckpt.get("num_classes", gk_cfg.get("num_classes", 2)))
    gk_classes = list(gk_ckpt.get("classes", gk_cfg.get("classes", GATEKEEPER_CLASSES)))

    main_backbone = main_ckpt.get("backbone_name", main_cfg.get("backbone", "mobilenet_v2"))
    main_num_classes = int(main_ckpt.get("num_classes", main_cfg.get("num_classes", 5)))
    main_classes = list(main_ckpt.get("classes", main_cfg.get("classes", CLASSES_5)))

    bundle = {
        "bundle_format_version": "1.0",
        "project": "Iris Vision - AI Sentinel",
        "image_size": list(IMAGE_SIZE),
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "medical_classes": list(CLASSES),
        "thresholds": {
            "confidence_threshold": float(CONFIDENCE_THRESHOLD),
            "gatekeeper_eye_threshold": float(GATEKEEPER_EYE_THRESHOLD),
            "l2_non_fundus_threshold": float(L2_NON_FUNDUS_THRESHOLD),
        },
        "gatekeeper": {
            "backbone_name": gk_backbone,
            "num_classes": gk_num_classes,
            "classes": gk_classes,
            "eye_threshold": float(GATEKEEPER_EYE_THRESHOLD),
            "epoch": gk_ckpt.get("epoch"),
            "config": gk_cfg,
            "model_state_dict": gk_ckpt["model_state_dict"],
        },
        "main_model": {
            "backbone_name": main_backbone,
            "num_classes": main_num_classes,
            "classes": main_classes,
            "epoch": main_ckpt.get("epoch"),
            "best_val_f1": main_ckpt.get("best_val_f1"),
            "best_val_acc": main_ckpt.get("best_val_acc"),
            "config": main_cfg,
            "model_state_dict": main_ckpt["model_state_dict"],
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output_path)

    if verify:
        reloaded = torch.load(output_path, map_location="cpu", weights_only=False)
        torch.manual_seed(42)
        dummy = torch.randn(1, 3, *IMAGE_SIZE)

        # Verify Gatekeeper numerical parity
        gk_orig = build_model(gk_backbone, gk_num_classes, pretrained=False).eval()
        gk_orig.load_state_dict(gk_ckpt["model_state_dict"])
        gk_bund = build_model(
            reloaded["gatekeeper"]["backbone_name"],
            reloaded["gatekeeper"]["num_classes"],
            pretrained=False,
        ).eval()
        gk_bund.load_state_dict(reloaded["gatekeeper"]["model_state_dict"])

        # Verify Main 5-class numerical parity
        m_orig = build_model(main_backbone, main_num_classes, pretrained=False).eval()
        m_orig.load_state_dict(main_ckpt["model_state_dict"])
        m_bund = build_model(
            reloaded["main_model"]["backbone_name"],
            reloaded["main_model"]["num_classes"],
            pretrained=False,
        ).eval()
        m_bund.load_state_dict(reloaded["main_model"]["model_state_dict"])

        with torch.no_grad():
            if not torch.allclose(gk_orig(dummy), gk_bund(dummy), atol=1e-6):
                raise RuntimeError("Gatekeeper output mismatch after bundling!")
            if not torch.allclose(m_orig(dummy), m_bund(dummy), atol=1e-6):
                raise RuntimeError("Main 5-class output mismatch after bundling!")

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved verified model bundle: {output_path} ({size_mb:.2f} MB)")
    print(
        f"     - Gatekeeper : {gk_backbone} ({gk_num_classes} classes: {gk_classes})\n"
        f"     - Main Model : {main_backbone} ({main_num_classes} classes: {main_classes})"
    )
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bundle Gatekeeper + 5-Class Classifier into one .pth file."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_BUNDLE_OUTPUT,
        help="Destination path for the combined .pth bundle.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    create_model_bundle(output_path=args.output, verify=True)
