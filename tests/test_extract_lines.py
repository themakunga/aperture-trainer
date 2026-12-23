import csv
import importlib.util
from pathlib import Path
from unittest import TestCase, mock

spec = importlib.util.spec_from_file_location(
    "extract_lines", Path(__file__).parents[1] / "scripts/extract_lines.py"
)
extract_lines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract_lines)


class ExtractTests(TestCase):
    def test_extract_and_preserve_existing_metadata(self):
        import tempfile

        html = b'<ul><li>"<i>Hello?</i>" | <a href="https://example.org/voice.wav">Download</a><a href="https://example.org/voice.wav">Play</a></li></ul>'
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(extract_lines, "fetch", side_effect=[html, b"audio", html]),
        ):
            output = Path(directory)
            config = {"name": "Wheatley", "lang": "US-en", "url_path": "/lines"}
            self.assertEqual(extract_lines.extract(config, "https://example.org/wiki", output), 1)
            folder = output / "Wheatley" / "US-en"
            with (folder / "metadata.csv").open(encoding="utf-8") as file:
                rows = list(csv.reader(file, delimiter="|"))
            self.assertEqual(rows[0][1], "Hello?")
            self.assertEqual((folder / rows[0][0]).read_bytes(), b"audio")
            with self.assertRaises(FileExistsError):
                extract_lines.extract(config, "https://example.org/wiki", output)
            self.assertEqual((folder / rows[0][0]).read_bytes(), b"audio")

    def test_nested_list_and_invalid_path(self):
        parser = extract_lines.VoiceLines()
        parser.feed(
            '<li>"Parent" <a href="a.wav">Download</a><ul><li>"Child" <a href="b.wav">Download</a></li></ul></li>'
        )
        self.assertCountEqual(parser.lines, [("a.wav", "Parent"), ("b.wav", "Child")])
        with self.assertRaises(ValueError):
            extract_lines.extract({"name": "..", "lang": "en"}, "https://example.org", Path("."))
