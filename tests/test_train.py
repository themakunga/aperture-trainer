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
    @patch.object(train.subprocess, "run")
    def test_export_matches_aperture_tts_layout_and_preserves_existing_files(self, run_command):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "training"
            saved = run / "lightning_logs/version_0/checkpoints/last.ckpt"
            saved.parent.mkdir(parents=True)
            saved.write_bytes(b"checkpoint")
            (run / "config.json").write_text('{"test": true}', encoding="utf-8")
            repo = root / "Aperture-TTS"
            (repo / ".git").mkdir(parents=True)

            def export(command, **kwargs):
                Path(command[-1]).write_bytes(b"model")

            run_command.side_effect = export
            model, config = train.export_model(run, "wheatley_es", "python", repo)
            self.assertEqual(model, repo / "models/wheatley/es/model.onnx")
            self.assertEqual(model.read_bytes(), b"model")
            self.assertEqual(config.read_text(), '{"test": true}')
            with self.assertRaises(FileExistsError):
                train.export_model(run, "wheatley_es", "python", repo)
            self.assertEqual(model.read_bytes(), b"model")
            self.assertEqual(run_command.call_count, 1)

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
