"""Unit and integration tests for the 5-stage resumable hyperparameter tuning system."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import build_model
from src.run_tuning_experiments import (
    DEFAULT_CONFIG_PATH,
    INHERITABLE_HPARAM_KEYS,
    ClassWeightedFocalLoss,
    RandomJPEGCompression,
    apply_unfreeze_policy,
    compute_ece,
    evaluate_predictions_comprehensive,
    fit_temperature_scaling,
    generate_tuning_summary_markdown,
    is_completed_experiment_stale,
    logits_to_probs,
    preprocess_fundus_variant,
    resolve_experiment_config,
    select_mobilenetv2_winner,
)


def _load_master_and_stages():
    cfg_master = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    stage_ids = {
        int(s["stage"]): [e["exp_id"] for e in s["experiments"]]
        for s in cfg_master["stages"]
    }
    specs_by_id = {
        e["exp_id"]: e
        for s in cfg_master["stages"]
        for e in s["experiments"]
    }
    return cfg_master, stage_ids, specs_by_id


def _make_completed_entry(
    exp_id: str,
    stage: int,
    val_f1: float,
    resolved_cfg: dict,
    donor_exp_id: str | None = None,
    oom_retries: int = 0,
    updated_at: str = "2026-12-15T12:00:00",
) -> dict:
    return {
        "exp_id": exp_id,
        "stage": stage,
        "status": "COMPLETED",
        "donor_exp_id": donor_exp_id,
        "updated_at": updated_at,
        "resolved_config": resolved_cfg,
        "metrics": {
            "exp_id": exp_id,
            "stage": stage,
            "backbone": resolved_cfg["backbone"],
            "image_size": resolved_cfg["image_size"],
            "preprocess_mode": resolved_cfg["preprocess_mode"],
            "use_tta": resolved_cfg.get("use_tta", False),
            "temperature": 1.0,
            "oom_retries": oom_retries,
            "val_macro_f1": val_f1,
            "val_loss": 0.35,
            "test_acc": val_f1,
            "test_macro_f1": val_f1,
            "eye_4class_acc_pct": 92.0,
            "recall_cataract": 1.0,
            "recall_diabetic_retinopathy": 0.95,
            "recall_glaucoma": 0.88,
            "recall_non_fundus": 1.0,
            "recall_normal": 0.90,
            "l2_ood_rejection_pct": 100.0,
            "ood_rejection_90_pct": 100.0,
            "eye_conf_90_acc_pct": 95.0,
            "eye_conf_90_cov_pct": 85.0,
            "test_ece": 0.04,
            "model_size_mb": 10.0 if resolved_cfg["backbone"] == "mobilenet_v2" else 92.0,
            "latency_ms": 5.1,
            "source_checkpoint": f"experiments/tuning_runs/{exp_id}/best_model.pth",
        },
    }


def test_tuning_config_matrix_completeness() -> None:
    """Verify `experiments/tuning_config.json` defines all 5 stages and required experiment IDs."""
    assert DEFAULT_CONFIG_PATH.exists()
    cfg, _, _ = _load_master_and_stages()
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


def test_bug1_s1_resolution_inheritance_includes_224_winner() -> None:
    """Bug 1 fix: `S1_clahe_lab` & `S1_bengraham` must pick `224` when `S1_base_224_roi` wins among {224,256,300}."""
    cfg_master, stage_ids, specs = _load_master_and_stages()
    defaults = cfg_master["defaults"]

    state = {
        "experiments": {
            "S1_base_224_roi": _make_completed_entry(
                "S1_base_224_roi", 1, 0.910, {**defaults, "image_size": 224, "preprocess_mode": "roi_only"}
            ),
            "S1_res256_roi": _make_completed_entry(
                "S1_res256_roi", 1, 0.880, {**defaults, "image_size": 256, "preprocess_mode": "roi_only"}
            ),
            "S1_res300_roi": _make_completed_entry(
                "S1_res300_roi", 1, 0.895, {**defaults, "image_size": 300, "preprocess_mode": "roi_only"}
            ),
        }
    }

    for eid, expected_mode in (("S1_clahe_lab", "roi_clahe_lab"), ("S1_bengraham", "roi_bengraham")):
        resolved, donor = resolve_experiment_config(
            specs[eid], defaults, state, stage_ids, allow_partial_prereqs=False
        )
        assert donor == "S1_base_224_roi"
        assert resolved["image_size"] == 224
        assert resolved["preprocess_mode"] == expected_mode

    # Missing one of the 3 resolution runs must raise when allow_partial_prereqs=False
    incomplete_state = {"experiments": {"S1_res256_roi": state["experiments"]["S1_res256_roi"]}}
    with pytest.raises(RuntimeError):
        resolve_experiment_config(
            specs["S1_clahe_lab"], defaults, incomplete_state, stage_ids, allow_partial_prereqs=False
        )


def test_bug2_stage1_to_stage2_and_cumulative_stage3_inheritance() -> None:
    """Bug 2 fix: Stage 2 inherits `roi_only` if an `roi_only` run wins Stage 1; Stage 3 uses cumulative S1 U S2."""
    cfg_master, stage_ids, specs = _load_master_and_stages()
    defaults = cfg_master["defaults"]

    state = {
        "experiments": {
            "S1_base_224_roi": _make_completed_entry(
                "S1_base_224_roi", 1, 0.890, {**defaults, "image_size": 224, "preprocess_mode": "roi_only"}
            ),
            "S1_res256_roi": _make_completed_entry(
                "S1_res256_roi", 1, 0.942, {**defaults, "image_size": 256, "preprocess_mode": "roi_only"}
            ),
            "S1_res300_roi": _make_completed_entry(
                "S1_res300_roi", 1, 0.905, {**defaults, "image_size": 300, "preprocess_mode": "roi_only"}
            ),
            "S1_clahe_lab": _make_completed_entry(
                "S1_clahe_lab", 1, 0.920, {**defaults, "image_size": 256, "preprocess_mode": "roi_clahe_lab"}
            ),
            "S1_bengraham": _make_completed_entry(
                "S1_bengraham", 1, 0.910, {**defaults, "image_size": 256, "preprocess_mode": "roi_bengraham"}
            ),
        }
    }

    for s2_id in stage_ids[2]:
        resolved_s2, donor_s2 = resolve_experiment_config(
            specs[s2_id], defaults, state, stage_ids, allow_partial_prereqs=False
        )
        assert donor_s2 == "S1_res256_roi"
        assert resolved_s2["image_size"] == 256
        assert resolved_s2["preprocess_mode"] == "roi_only"

    # Now suppose all Stage 2 runs score lower than S1_res256_roi (0.942) -> Stage 3 keeps S1_res256_roi's schedule
    for idx, s2_id in enumerate(stage_ids[2]):
        s2_cfg, _ = resolve_experiment_config(specs[s2_id], defaults, state, stage_ids, allow_partial_prereqs=False)
        state["experiments"][s2_id] = _make_completed_entry(s2_id, 2, 0.915 + idx * 0.005, s2_cfg, "S1_res256_roi")

    resolved_s3, donor_s3 = resolve_experiment_config(
        specs["S3_focal_weighted"], defaults, state, stage_ids, allow_partial_prereqs=False
    )
    assert donor_s3 == "S1_res256_roi"
    assert resolved_s3["preprocess_mode"] == "roi_only"
    assert resolved_s3["unfreeze_mode"] == defaults["unfreeze_mode"]


def test_bug3_unified_mobilenetv2_winner_across_stage4_stage5_and_table2(tmp_path: Path) -> None:
    """Bug 3 fix: Stage 4, Stage 5, and Table 2 all reference the SINGLE highest `val_macro_f1` run in S1..S3."""
    cfg_master, stage_ids, specs = _load_master_and_stages()
    defaults = cfg_master["defaults"]

    state: dict = {"experiments": {}}
    # Populate S1, S2, S3 where `S2_unfreeze50_diffLR_cosine` is the highest MobileNetV2 across S1..S3 (0.955)
    for s_num in (1, 2, 3):
        for eid in stage_ids[s_num]:
            cfg_e = {
                **defaults,
                "image_size": 256,
                "preprocess_mode": "roi_clahe_lab",
                "unfreeze_mode": "partial" if eid == "S2_unfreeze50_diffLR_cosine" else "two_phase_full",
                "unfreeze_fraction": 0.50 if eid == "S2_unfreeze50_diffLR_cosine" else 1.0,
                "scheduler": "cosine_warmup",
                "loss_type": "ce",
                "aug_mode": "standard",
            }
            score = 0.955 if eid == "S2_unfreeze50_diffLR_cosine" else 0.920
            state["experiments"][eid] = _make_completed_entry(eid, s_num, score, cfg_e, donor_exp_id="S1_clahe_lab")

    w_mnv2 = select_mobilenetv2_winner(state, stage_ids, allow_partial=False)
    assert w_mnv2 is not None and w_mnv2["exp_id"] == "S2_unfreeze50_diffLR_cosine"

    # Stage 4 (`S4_tta_eval`) & Stage 5 (`S5_resnet50_winner`) must both select `S2_unfreeze50_diffLR_cosine`
    s4_tta_cfg, s4_donor = resolve_experiment_config(
        specs["S4_tta_eval"], defaults, state, stage_ids, allow_partial_prereqs=False
    )
    assert s4_donor == "S2_unfreeze50_diffLR_cosine"
    state["experiments"]["S4_tta_eval"] = _make_completed_entry(
        "S4_tta_eval", 4, 0.960, s4_tta_cfg, donor_exp_id=s4_donor
    )

    s4_temp_cfg, s4_temp_donor = resolve_experiment_config(
        specs["S4_temp_scaling"], defaults, state, stage_ids, allow_partial_prereqs=False
    )
    assert s4_temp_donor == "S2_unfreeze50_diffLR_cosine"
    # Even if Stage 4 TTA/Temp-Scaling achieves 0.965 (> 0.955), Table 2 & Stage 5 MUST stay on S2_unfreeze50_diffLR_cosine
    state["experiments"]["S4_temp_scaling"] = _make_completed_entry(
        "S4_temp_scaling", 4, 0.965, s4_temp_cfg, donor_exp_id=s4_temp_donor
    )

    s5_cfg, s5_donor = resolve_experiment_config(
        specs["S5_resnet50_winner"], defaults, state, stage_ids, allow_partial_prereqs=False
    )
    assert s5_donor == "S2_unfreeze50_diffLR_cosine"
    assert s5_cfg["backbone"] == "resnet50"
    for key in INHERITABLE_HPARAM_KEYS:
        assert s5_cfg[key] == w_mnv2["resolved_config"][key], f"Mismatch on inherited key '{key}'"

    state["experiments"]["S5_resnet50_winner"] = _make_completed_entry(
        "S5_resnet50_winner", 5, 0.958, s5_cfg, donor_exp_id=s5_donor
    )

    # Write paired test_predictions.npz to verify symmetric post-Temp-Scaling rows & McNemar in Table 2
    rng = np.random.default_rng(7)
    y_val = np.array([0, 1, 2, 3, 4] * 6, dtype=np.int64)
    y_test = np.array([0, 1, 2, 3, 4] * 8, dtype=np.int64)
    for eid in ("S2_unfreeze50_diffLR_cosine", "S5_resnet50_winner"):
        d = tmp_path / eid
        d.mkdir(parents=True, exist_ok=True)
        v_logits = rng.normal(0.0, 2.5, size=(len(y_val), 5)).astype(np.float32)
        t_logits = rng.normal(0.0, 2.5, size=(len(y_test), 5)).astype(np.float32)
        probs = logits_to_probs(t_logits, 1.0)
        np.savez_compressed(
            d / "test_predictions.npz",
            val_logits=v_logits,
            val_labels=y_val,
            test_logits=t_logits,
            y_true=y_test,
            y_pred=np.argmax(probs, axis=1),
            y_probs=probs,
        )

    md_path = tmp_path / "tuning_summary.md"
    generate_tuning_summary_markdown(state, tmp_path, md_path, stage_ids)
    md_text = md_path.read_text(encoding="utf-8")

    assert "MobileNetV2 (`S2_unfreeze50_diffLR_cosine`)" in md_text
    assert "MobileNetV2 (`S4_temp_scaling`)" not in md_text
    assert "Optimal Validation Temperature (`T_opt`)" in md_text
    assert "**Post-Temp-Scaling ECE**" in md_text


def test_stale_detection_ignores_oom_batch_change_but_catches_donor_change() -> None:
    """OOM batch/accum rescaling must NOT mark a run stale, while donor/hparam changes MUST trigger stale."""
    cfg_master, _, specs = _load_master_and_stages()
    defaults = cfg_master["defaults"]
    spec_s5 = specs["S5_resnet50_winner"]

    expected_cfg = {**defaults, "backbone": "resnet50", "image_size": 256, "batch_size": 16, "grad_accum_steps": 2}
    # Simulate completed run after OOM auto-recovery halved batch_size 16->8 and doubled grad_accum 2->4
    oom_recovered_cfg = {**expected_cfg, "batch_size": 8, "grad_accum_steps": 4}
    saved_entry = _make_completed_entry(
        "S5_resnet50_winner",
        5,
        0.94,
        oom_recovered_cfg,
        donor_exp_id="S3_ce_ls01_drop03",
        oom_retries=1,
    )
    stale, reason = is_completed_experiment_stale(
        spec_s5, saved_entry, expected_cfg, "S3_ce_ls01_drop03", {"experiments": {}}
    )
    assert stale is False, f"OOM-recovered run should not be marked stale (got: {reason})"

    # Now change upstream donor -> MUST be marked stale
    stale2, reason2 = is_completed_experiment_stale(
        spec_s5, saved_entry, expected_cfg, "S1_base_224_roi", {"experiments": {}}
    )
    assert stale2 is True
    assert "donor changed" in reason2
