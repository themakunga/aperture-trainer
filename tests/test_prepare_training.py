import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "prepare_training", Path(__file__).parents[1] / "scripts/prepare_training.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PrepareTrainingTests(unittest.TestCase):
    def test_manifest_and_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "voice.wav").write_bytes(b"audio")
            (root / "metadata.csv").write_text('voice.wav|"Hola, mundo"\n', encoding="utf-8")
            output = root / "train.jsonl"
            self.assertEqual(module.prepare(root, root / "voice.wav", output), 1)
            self.assertEqual(json.loads(output.read_text())["text"], "Hola, mundo")
            with self.assertRaises(FileExistsError):
                module.prepare(root, root / "voice.wav", output)

    def test_rejects_path_outside_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (root / "voice.wav").write_bytes(b"audio")
            (data / "metadata.csv").write_text("../voice.wav|Hello\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                module.prepare(data, root / "voice.wav", root / "train.jsonl")


if __name__ == "__main__":
    unittest.main()
