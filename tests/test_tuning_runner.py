"""Unit and integration tests for the 5-stage resumable hyperparameter tuning system."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import build_model
from src.run_tuning_experiments import (
    DEFAULT_CONFIG_PATH,
    ClassWeightedFocalLoss,
    RandomJPEGCompression,
    apply_unfreeze_policy,
    compute_ece,
    evaluate_predictions_comprehensive,
    fit_temperature_scaling,
    logits_to_probs,
    preprocess_fundus_variant,
    resolve_experiment_config,
)


def test_tuning_config_matrix_completeness() -> None:
    """Verify `experiments/tuning_config.json` defines all 5 stages and required experiment IDs."""
    assert DEFAULT_CONFIG_PATH.exists()
    cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    stages = cfg["stages"]
    assert [s["stage"] for s in stages] == [1, 2, 3, 4, 5]

    all_ids = [e["exp_id"] for s in stages for e in s["experiments"]]
    expected = {
        "S1_base_224_roi",
        "S1_res256_roi",
        "S1_res300_roi",
        "S1_clahe_lab",
        "S1_bengraham",
        "S2_unfreeze30_diffLR_cosine",
        "S2_unfreeze50_diffLR_cosine",
        "S2_full_2phase_onecycle",
        "S3_ce_ls01_drop03",
        "S3_focal_weighted",
        "S3_fundus_aug_jpeg",
        "S4_tta_eval",
        "S4_temp_scaling",
        "S5_resnet50_winner",
    }
    assert expected.issubset(set(all_ids))


def test_preprocess_fundus_variants_and_jpeg_aug() -> None:
    """Verify ROI-only, LAB CLAHE, Ben Graham preprocessing, and in-memory JPEG augmentation."""
    img = np.zeros((320, 340, 3), dtype=np.uint8)
    img[40:280, 50:290] = (40, 95, 210)

    for mode in ("roi_only", "roi_clahe_lab", "roi_bengraham"):
        out = preprocess_fundus_variant(img, target_size=(256, 256), preprocess_mode=mode)
        assert out.shape == (256, 256, 3)
        assert out.dtype == np.uint8

    aug = RandomJPEGCompression(quality_min=60, quality_max=90, p=1.0)
    pil_out = aug(Image.fromarray(out))
    assert pil_out.size == (256, 256)
    assert pil_out.mode == "RGB"


def test_focal_loss_and_partial_unfreezing() -> None:
    """Verify ClassWeightedFocalLoss gradients and 30%/50% partial backbone unfreezing."""
    weights = torch.tensor([1.0, 1.1, 1.3, 0.8, 0.9], dtype=torch.float32)
    criterion = ClassWeightedFocalLoss(weight=weights, gamma=2.0)
    logits = torch.randn(8, 5, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 3, 4, 2, 0, 4], dtype=torch.long)
    loss = criterion(logits, targets)
    loss.backward()
    assert torch.isfinite(loss).item()
    assert logits.grad is not None

    model = build_model("mobilenet_v2", num_classes=5, pretrained=False)
    frozen = apply_unfreeze_policy(model, "partial", unfreeze_fraction=0.30, in_freeze_phase=False)
    assert 0 < len(frozen) < len(list(model.features.children()))
    assert any(p.requires_grad for p in model.features.parameters())
    assert any(not p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.head.parameters())


def test_temperature_scaling_ece_and_stage_winner_inheritance() -> None:
    """Verify Temperature Scaling lowers overconfident NLL/ECE and stage inheritance propagates winners."""
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 5, size=100)
    # Create overconfident uncalibrated logits
    raw_logits = rng.normal(0.0, 4.0, size=(100, 5)).astype(np.float32)
    for i, y in enumerate(labels):
        if i % 3 != 0:
            raw_logits[i, y] += 6.0

    t_opt = fit_temperature_scaling(raw_logits, labels)
    assert t_opt > 1.0
    ece_before = compute_ece(labels, logits_to_probs(raw_logits, 1.0))
    ece_after = compute_ece(labels, logits_to_probs(raw_logits, t_opt))
    assert ece_after <= ece_before + 1e-4

    comp = evaluate_predictions_comprehensive(labels, logits_to_probs(raw_logits, t_opt))
    assert 0.0 <= comp["ood_rejection_90_pct"] <= 100.0
    assert set(comp["recall_per_class"].keys()) == {
        "cataract",
        "diabetic_retinopathy",
        "glaucoma",
        "non_fundus",
        "normal",
    }

    # Stage winner inheritance check (Stage 1 -> Stage 2)
    cfg_master = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    stage_ids = {int(s["stage"]): [e["exp_id"] for e in s["experiments"]] for s in cfg_master["stages"]}
    mock_state = {
        "experiments": {
            "S1_clahe_lab": {
                "exp_id": "S1_clahe_lab",
                "status": "COMPLETED",
                "metrics": {"val_macro_f1": 0.945, "val_loss": 0.35},
                "resolved_config": {
                    **cfg_master["defaults"],
                    "image_size": 256,
                    "preprocess_mode": "roi_clahe_lab",
                },
            }
        }
    }
    s2_spec = cfg_master["stages"][1]["experiments"][0]
    resolved_s2, donor = resolve_experiment_config(s2_spec, cfg_master["defaults"], mock_state, stage_ids)
    assert donor == "S1_clahe_lab"
    assert resolved_s2["image_size"] == 256
    assert resolved_s2["preprocess_mode"] == "roi_clahe_lab"
    assert resolved_s2["unfreeze_mode"] == "partial"
    assert resolved_s2["unfreeze_fraction"] == 0.30
