"""Checks the app imports Script 09 from its parent research project."""
import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
import config
from anomaly_service import _scorer


class TestParentResearchIntegration(unittest.TestCase):
    def test_parent_project_layout(self):
        self.assertEqual(config.APP_DIR, BACKEND.parent)
        self.assertEqual(config.RESEARCH_ROOT, config.APP_DIR.parent)
        self.assertEqual(config.FRONTEND_DIR, config.APP_DIR / "frontend")

    def test_detector_is_shared_not_duplicated(self):
        self.assertFalse((BACKEND / "09_transaction_profile_anomaly_dynamic_k.py").exists())
        self.assertEqual(config.DETECTOR_PATH.name, "09_transaction_profile_anomaly_dynamic_k.py")
        self.assertEqual(config.DETECTOR_PATH.parent, config.FRAUD_PROJECT_DIR)
        self.assertTrue(config.DETECTOR_PATH.is_file(),
                        f"Place the existing research Script 09 here: {config.DETECTOR_PATH}")
        self.assertTrue(hasattr(_scorer(), "score_transactions"))
        self.assertTrue(hasattr(_scorer(), "sha256"))


if __name__ == "__main__":
    unittest.main()
