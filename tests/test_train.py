import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
spec = importlib.util.spec_from_file_location(
    "train", Path(__file__).parents[1] / "scripts/train.py"
)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


class TrainingTests(unittest.TestCase):
    def test_dataset_validation_and_latest_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.wav").write_bytes(b"audio")
            (root / "metadata.csv").write_text("a.wav|Hello\n", encoding="utf-8")
            train.validate_dataset(root)
            self.assertIsNone(train.checkpoint(root))
            saved = root / "lightning_logs/version_0/checkpoints/last.ckpt"
            saved.parent.mkdir(parents=True)
            saved.write_bytes(b"checkpoint")
            self.assertEqual(train.checkpoint(root), saved)
            (root / "metadata.csv").write_text("missing.wav|Hello\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                train.validate_dataset(root)

    @patch.object(train.subprocess, "run")
    def test_accelerator_selection_requires_available_gpu(self, run):
        self.assertEqual(train.accelerator("Darwin", "python"), "mps")
        self.assertIn("torch.backends.mps.is_available()", run.call_args.args[0][2])
        self.assertEqual(train.accelerator("Linux", "python"), "cuda")
        self.assertIn("torch.cuda.is_available()", run.call_args.args[0][2])
        with self.assertRaises(ValueError):
            train.accelerator("Windows", "python")


if __name__ == "__main__":
    unittest.main()
