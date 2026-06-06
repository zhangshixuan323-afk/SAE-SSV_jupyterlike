from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UTILS_PATH = PROJECT_ROOT / "SAESTEER" / "utils.py"


class UtilsEnvironmentTests(unittest.TestCase):
    def test_setup_environment_does_not_call_hf_login(self):
        source = UTILS_PATH.read_text(encoding="utf-8")

        self.assertIn('"HUGGINGFACE_HUB_TOKEN"', source)
        self.assertNotIn("huggingface_hub import login", source)
        self.assertNotIn("login(token=hf_token", source)


if __name__ == "__main__":
    unittest.main()
