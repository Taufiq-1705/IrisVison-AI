"""Automated verification tests for the standalone Railway bundle (`deploy_railway/`).

Verifies:
1. `app_standalone.py` has zero imports from `src`, `pandas`, `sklearn`, `matplotlib`, `seaborn`.
2. `ai_sentinel_bundle.pth` loads both Gatekeeper and 5-Class models cleanly via `GET /health`.
3. `POST /api/v1/predict` produces identical predictions & probabilities to `app/main.py` on real fundus data.
4. OOD rejection (`HTTP 422`) and technical validation (`HTTP 400`) work identically.
"""

import ast
import io
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app as modular_app
from deploy_railway.app_standalone import app as standalone_app
from tests.test_api import get_one_test_image_per_class

STANDALONE_PY = PROJECT_ROOT / "deploy_railway" / "app_standalone.py"
BUNDLE_PTH = PROJECT_ROOT / "deploy_railway" / "ai_sentinel_bundle.pth"


def test_standalone_has_no_research_or_src_imports() -> None:
    """Ensure `app_standalone.py` is truly self-contained for lightweight Railway builds."""
    assert STANDALONE_PY.exists()
    assert BUNDLE_PTH.exists(), f"Expected bundled checkpoint at {BUNDLE_PTH}"

    tree = ast.parse(STANDALONE_PY.read_text(encoding="utf-8"))
    forbidden_roots = {"src", "pandas", "sklearn", "matplotlib", "seaborn", "tqdm", "pytest"}

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    overlap = imported_roots.intersection(forbidden_roots)
    assert not overlap, f"Standalone app imports forbidden modules: {overlap}"


def test_standalone_health_ood_and_prediction_parity() -> None:
    """Verify standalone bundle server matches modular `app/main.py` end-to-end."""
    samples = get_one_test_image_per_class()
    sample_path = next(iter(samples.values()))
    img_bytes = sample_path.read_bytes()

    with TestClient(modular_app) as mod_client, TestClient(standalone_app) as std_client:
        # 1. Health check & UI
        h_resp = std_client.get("/health")
        assert h_resp.status_code == 200
        h_data = h_resp.json()
        assert h_data["status"] == "healthy"
        assert h_data["model_name"] == "ai_sentinel_bundle.pth"
        assert h_data["model_loaded"] is True
        assert h_data["gatekeeper_loaded"] is True
        assert h_data["ood_defense_enabled"] is True
        assert h_data["confidence_threshold"] == 0.90

        ui_resp = std_client.get("/")
        assert ui_resp.status_code == 200
        assert "AI Sentinel" in ui_resp.text

        # 2. Exact prediction parity on unseen fundus image
        mod_pred = mod_client.post(
            "/api/v1/predict",
            files={"file": (sample_path.name, img_bytes, "image/jpeg")},
        )
        std_pred = std_client.post(
            "/api/v1/predict",
            files={"file": (sample_path.name, img_bytes, "image/jpeg")},
        )
        assert mod_pred.status_code == 200
        assert std_pred.status_code == 200

        m_json = mod_pred.json()
        s_json = std_pred.json()
        assert s_json["predicted_class"] == m_json["predicted_class"]
        assert abs(s_json["confidence"] - m_json["confidence"]) <= 1e-3
        assert abs(s_json["gatekeeper_eye_score"] - m_json["gatekeeper_eye_score"]) <= 1e-3
        assert s_json["probabilities"] == m_json["probabilities"]
        assert s_json["gradcam_base64"].startswith("data:image/jpeg;base64,")

        # 3. OOD rejection (HTTP 422) on plain white image
        buf = io.BytesIO()
        Image.new("RGB", (256, 256), color=(250, 250, 250)).save(buf, format="PNG")
        ood_resp = std_client.post(
            "/api/v1/predict",
            files={"file": ("white.png", buf.getvalue(), "image/png")},
        )
        assert ood_resp.status_code == 422
        assert ood_resp.json()["status"] == "rejected_ood"

        # 4. Technical validation rejection (HTTP 400) on spoofed bytes
        bad_resp = std_client.post(
            "/api/v1/predict",
            files={"file": ("fake.jpg", b"not-a-real-jpeg", "image/jpeg")},
        )
        assert bad_resp.status_code == 400
