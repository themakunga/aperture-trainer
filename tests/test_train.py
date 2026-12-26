import importlib.util
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
spec = importlib.util.spec_from_file_location(
    "train", Path(__file__).parents[1] / "scripts/train.py"
)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)


class TrainingTests(unittest.TestCase):
    def test_training_log_eta_uses_remaining_epochs_without_terminal_redraws(self):
        line = "Epoch 2: 50%|#####     | 46/92 [01:00<01:00, 0.77it/s]\r"
        self.assertEqual(
            train.log_progress(line, 10),
            line[:-1] + " | Epoch ETA: 01:00 | Training ETA: 0:15:00",
        )
        self.assertIn("Training: open-ended", train.log_progress(line, -1))
        pending = "Epoch 0: 0%|          | 0/92 [00:00<?, ?it/s]\r"
        self.assertEqual(train.log_progress(pending, 10), pending.rstrip("\r"))
        self.assertEqual(train.log_progress("Validation: 50%\x1b[A\r", 10), "Validation: 50%")

    def test_export_discovers_nested_checkout_and_honors_explicit_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "aperture/aperture-tts"
            (nested / ".git").mkdir(parents=True)
            with (
                patch.object(train, "ROOT", root / "aperture-trainer"),
                patch.dict(train.os.environ, {}, clear=True),
            ):
                self.assertEqual(train.export_repository(), nested)
                with patch.dict(train.os.environ, {"APERTURE_TTS_DIR": str(root / "custom")}):
                    self.assertEqual(train.export_repository(), root / "custom")

    @patch.object(train, "validate_dataset")
    @patch.object(train, "accelerator", return_value="mps")
    @patch.object(train, "tmux")
    def test_resume_defaults_to_100_epochs_and_honors_override(self, tmux, accelerator, validate):
        tmux.return_value.returncode = 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "Wheatley/US-en/lightning_logs/version_1"
            (run / "checkpoints").mkdir(parents=True)
            (run / "checkpoints/last.ckpt").touch()
            (run / "config.yaml").write_text("trainer:\n  max_epochs: 20\n", encoding="utf-8")
            with (
                patch.object(train, "ROOT", root),
                patch.object(train, "WORK", root),
                patch.object(
                    sys, "argv", ["train.py", "train-resume", "instructions/wheatley_en.yaml"]
                ),
                patch.dict(train.os.environ, {}, clear=True),
            ):
                train.main()
                self.assertIn("--trainer.max_epochs 100", tmux.call_args.args[-1])
                with patch.dict(train.os.environ, {"PIPER_MAX_EPOCHS": "25"}):
                    train.main()
                self.assertIn("--trainer.max_epochs 25", tmux.call_args.args[-1])

    @patch.object(train.os, "kill")
    @patch.object(train, "tmux")
    def test_stop_targets_the_training_pane(self, tmux, kill):
        tmux.return_value.returncode = 0
        tmux.return_value.stdout = "1234\n"
        with patch.object(sys, "argv", ["train.py", "train-stop", "instructions/wheatley_en.yaml"]):
            train.main()
        tmux.assert_any_call("display-message", "-p", "-t", "=aperture-wheatley_en:", "#{pane_pid}")
        tmux.assert_called_with("send-keys", "-t", "=aperture-wheatley_en:", "C-c")
        kill.assert_called_once_with(1234, train.signal.SIGCONT)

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

    def test_dataset_audit_reports_mislabeled_audio_without_changing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with wave.open(str(root / "good.wav"), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(22050)
                audio.writeframes(b"\x00\x00" * 100)
            source = root / "wrong.wav"
            source.write_bytes(b"ID3mp3data")
            metadata = root / "metadata.csv"
            metadata.write_text("good.wav|Hello\nwrong.wav|Test\n", encoding="utf-8")
            with patch("builtins.print") as output:
                self.assertEqual(train.audit_dataset(root), 1)
            self.assertIn("wrong.wav contains .mp3", str(output.call_args_list))
            self.assertEqual(source.read_bytes(), b"ID3mp3data")
            self.assertEqual(metadata.read_text(), "good.wav|Hello\nwrong.wav|Test\n")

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
