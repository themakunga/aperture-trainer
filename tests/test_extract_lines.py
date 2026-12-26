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
            mock.patch.object(extract_lines, "fetch", side_effect=[html, b"RIFF0000WAVE", html]),
        ):
            output = Path(directory)
            config = {"name": "Wheatley", "lang": "US-en", "url_path": "/lines"}
            self.assertEqual(extract_lines.extract(config, "https://example.org/wiki", output), 1)
            folder = output / "Wheatley" / "US-en"
            with (folder / "metadata.csv").open(encoding="utf-8") as file:
                rows = list(csv.reader(file, delimiter="|"))
            self.assertEqual(rows[0][1], "Hello?")
            self.assertEqual((folder / rows[0][0]).read_bytes(), b"RIFF0000WAVE")
            with self.assertRaises(FileExistsError):
                extract_lines.extract(config, "https://example.org/wiki", output)
            self.assertEqual((folder / rows[0][0]).read_bytes(), b"RIFF0000WAVE")

    def test_names_download_by_actual_format(self):
        import tempfile

        html = b'<li>"Hello" <a href="https://example.org/voice.wav">Play</a></li>'
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(extract_lines, "fetch", side_effect=[html, b"ID3mp3data"]),
        ):
            output = Path(directory)
            extract_lines.extract(
                {"name": "Wheatley", "lang": "US-en", "url_path": "/"},
                "https://example.org",
                output,
            )
            folder = output / "Wheatley" / "US-en"
            with (folder / "metadata.csv").open(encoding="utf-8") as file:
                row = next(csv.reader(file, delimiter="|"))
            self.assertTrue(row[0].endswith(".mp3"))
            self.assertEqual((folder / row[0]).read_bytes(), b"ID3mp3data")

    def test_rejects_non_audio_download_without_writing_metadata(self):
        import tempfile

        html = b'<li>"Hello" <a href="https://example.org/voice.wav">Play</a></li>'
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(extract_lines, "fetch", side_effect=[html, b"not audio"]),
        ):
            output = Path(directory)
            with self.assertRaisesRegex(ValueError, "Unrecognized audio format"):
                extract_lines.extract(
                    {"name": "Wheatley", "lang": "US-en", "url_path": "/"},
                    "https://example.org",
                    output,
                )
            self.assertFalse((output / "Wheatley" / "US-en" / "metadata.csv").exists())

    def test_nested_list_and_invalid_path(self):
        parser = extract_lines.VoiceLines()
        parser.feed(
            '<li>"Parent" <a href="a.wav">Download</a><ul><li>"Child" <a href="b.wav">Download</a></li></ul></li>'
        )
        self.assertCountEqual(parser.lines, [("a.wav", "Parent"), ("b.wav", "Child")])
        with self.assertRaises(ValueError):
            extract_lines.extract({"name": "..", "lang": "en"}, "https://example.org", Path("."))
