import csv
import importlib.util
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from unittest import TestCase, mock, skipUnless

spec = importlib.util.spec_from_file_location(
    "extract_lines", Path(__file__).parents[1] / "scripts/extract_lines.py"
)
extract_lines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract_lines)


class ExtractTests(TestCase):
    config = {"name": "Wheatley", "lang": "US-en", "url_path": "/lines"}
    html = b'<li>"Hello?" | <a href="voice.wav">Download</a><a href="voice.wav">Play</a></li>'

    def compressed_clip(self, extension):
        return subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=duration=0.1",
                "-ac",
                "2",
                "-f",
                extension,
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        ).stdout

    def assert_training_wav(self, path):
        self.assertEqual(path.suffix, ".wav")
        with wave.open(str(path)) as clip:
            self.assertEqual(
                (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()), (1, 2, 22050)
            )
            self.assertGreater(clip.getnframes(), 0)

    @skipUnless(shutil.which("ffmpeg"), "FFmpeg is required to convert audio")
    def test_extract_converts_mislabeled_ogg_and_reuses_existing_metadata(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                extract_lines, "fetch", side_effect=[self.html, self.compressed_clip("ogg")]
            ) as fetch,
        ):
            output = Path(directory)
            self.assertEqual(
                extract_lines.extract(self.config, "https://example.org/wiki", output), 1
            )
            folder = output / "Wheatley" / "US-en"
            metadata = folder / "metadata.csv"
            original = metadata.read_bytes()
            with metadata.open(encoding="utf-8") as file:
                [(filename, transcript)] = csv.reader(file, delimiter="|")
            self.assertEqual(transcript, "Hello?")
            self.assert_training_wav(folder / filename)
            self.assertEqual(
                extract_lines.extract(self.config, "https://example.org/wiki", output), 1
            )
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(metadata.read_bytes(), original)

    @skipUnless(shutil.which("ffmpeg"), "FFmpeg is required to convert audio")
    def test_convert_existing_mislabeled_mp3_offline_and_preserve_sources(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(extract_lines, "fetch") as fetch,
        ):
            output = Path(directory)
            folder = output / "Wheatley" / "US-en"
            folder.mkdir(parents=True)
            source = folder / "voice.wav"
            clip = self.compressed_clip("mp3")
            source.write_bytes(clip)
            metadata = folder / "metadata.csv"
            original = 'voice.wav|"Hi | there"\nbroken.wav|Another line\n'
            metadata.write_text(original, encoding="utf-8")
            broken = folder / "broken.wav"
            broken.write_bytes(b"not audio")

            with self.assertRaisesRegex(ValueError, "Could not convert"):
                extract_lines.extract(self.config, "https://example.org", output)
            self.assertEqual(metadata.read_text(encoding="utf-8"), original)

            metadata.write_text(original.splitlines(keepends=True)[0], encoding="utf-8")
            self.assertEqual(extract_lines.extract(self.config, "https://example.org", output), 1)
            with metadata.open(encoding="utf-8") as file:
                [(filename, transcript)] = csv.reader(file, delimiter="|")
            self.assertEqual(transcript, "Hi | there")
            self.assert_training_wav(folder / filename)
            self.assertEqual(source.read_bytes(), clip)
            fetch.assert_not_called()

    @skipUnless(shutil.which("ffmpeg"), "FFmpeg is required to convert audio")
    def test_rejects_non_audio_download_without_writing_metadata(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(extract_lines, "fetch", side_effect=[self.html, b"not audio"]),
        ):
            output = Path(directory)
            with self.assertRaisesRegex(ValueError, "Could not convert"):
                extract_lines.extract(self.config, "https://example.org", output)
            self.assertFalse((output / "Wheatley" / "US-en" / "metadata.csv").exists())

    def test_nested_list_and_invalid_path(self):
        parser = extract_lines.VoiceLines()
        parser.feed(
            '<li>"Parent" <a href="a.wav">Download</a><ul><li>"Child" <a href="b.wav">Download</a></li></ul></li>'
        )
        self.assertCountEqual(parser.lines, [("a.wav", "Parent"), ("b.wav", "Child")])
        with self.assertRaises(ValueError):
            extract_lines.extract({"name": "..", "lang": "en"}, "https://example.org", Path("."))

    def test_transcript_inside_audio_anchor(self):
        parser = extract_lines.VoiceLines()
        parser.feed(
            '<ul><li><a href="line_es.wav">“<i>Hello</i> there?”</a>'
            '<ul><li><a href="another_es.wav">“Another line.”</a></li></ul>'
            '</li><li>“Use the text before the link.” <a href="third.wav">Play</a></li></ul>'
        )
        self.assertCountEqual(
            parser.lines,
            [
                ("line_es.wav", "Hello there?"),
                ("another_es.wav", "Another line."),
                ("third.wav", "Use the text before the link."),
            ],
        )
