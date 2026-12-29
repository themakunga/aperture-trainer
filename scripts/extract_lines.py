#!/usr/bin/env python3
"""Prepare Portal Wiki voice lines and transcripts as a WAV dataset."""

import argparse
import csv
import hashlib
import io
import subprocess
import sys
import tempfile
import wave
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = Path.home() / ".local/shared/apertrue-trainer/audio"
SAMPLE_RATE = 22050


def settings(path):
    # The instruction files use a flat mapping of plain scalar values.
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            key, value = line.split(":", 1)
            result[key.strip()] = value.strip()
    return result


class VoiceLines(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.lines = []

    def handle_starttag(self, tag, attrs):
        if tag == "li":
            self.stack.append({"text": [], "urls": {}, "anchor": None})
        elif self.stack and tag == "a":
            url = dict(attrs).get("href", "")
            if urlsplit(url).path.lower().endswith((".wav", ".ogg", ".mp3")):
                item = self.stack[-1]
                if url not in item["urls"]:
                    item["anchor"] = item["urls"][url] = []

    def handle_data(self, data):
        if self.stack:
            item = self.stack[-1]
            if item["anchor"] is not None:
                item["anchor"].append(data)
            elif not item["urls"]:
                item["text"].append(data)

    def handle_endtag(self, tag):
        if not self.stack:
            return
        if tag == "a":
            self.stack[-1]["anchor"] = None
        elif tag == "li":
            item = self.stack.pop()
            text = self.transcript(item["text"])
            for url, label in item["urls"].items():
                if transcript := text or self.transcript(label):
                    self.lines.append((url, transcript))

    @staticmethod
    def transcript(parts):
        return " ".join("".join(parts).split()).strip(' |"“”')


def fetch(url):
    request = Request(
        url, headers={"User-Agent": "ApertureTrainer/0.1 (voice dataset preparation)"}
    )
    with urlopen(request, timeout=30) as response:
        return response.read()


def audio_extension(header):
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return ".wav"
    if header.startswith(b"OggS"):
        return ".ogg"
    if header.startswith(b"ID3") or (
        len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0
    ):
        return ".mp3"
    raise ValueError("Unrecognized audio format")


def is_training_wav(path):
    try:
        with wave.open(str(path), "rb") as audio:
            frames = audio.getnframes()
            if frames == 0:
                return False
            audio.setpos(frames - 1)
            return (
                audio.getnchannels() == 1
                and audio.getsampwidth() == 2
                and audio.getframerate() == SAMPLE_RATE
                and len(audio.readframes(1)) == 2
            )
    except (EOFError, FileNotFoundError, wave.Error):
        return False


def convert_wav(source, target):
    if isinstance(source, Path):
        label, input_path, data = str(source), str(source), None
        with source.open("rb") as audio:
            header = audio.read(12)
    else:
        label, input_path, data = target.name, "pipe:0", source
        header = source[:12]
    try:
        input_format = audio_extension(header)[1:]
    except ValueError as error:
        raise ValueError(f"Could not convert {label}: {error}") from error
    if target.parent.is_symlink():
        raise ValueError(f"Invalid WAV output directory: {target.parent}")
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        temporary = Path(directory) / "clip.wav"
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-f",
                input_format,
                "-i",
                input_path,
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                str(temporary),
            ],
            input=data,
            capture_output=True,
            check=False,
        )
        if result.returncode or not is_training_wav(temporary):
            detail = result.stderr.decode(errors="replace").strip() or "no usable audio"
            raise ValueError(f"Could not convert {label}: {detail}")
        temporary.replace(target)


def write_metadata(metadata, rows, original=None):
    with tempfile.TemporaryDirectory(dir=metadata.parent) as directory:
        temporary = Path(directory) / metadata.name
        with temporary.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file, delimiter="|", lineterminator="\n").writerows(rows)
        if original is None:
            metadata.hardlink_to(temporary)
        else:
            if metadata.read_bytes() != original:
                raise ValueError(f"Metadata changed during conversion: {metadata}")
            temporary.replace(metadata)


def convert_dataset(metadata):
    destination = metadata.parent.resolve()
    original = metadata.read_bytes()
    reader = csv.reader(io.StringIO(original.decode("utf-8"), newline=""), delimiter="|")
    rows = []
    changed = False
    for line, row in enumerate(reader, 1):
        if len(row) != 2 or not row[1].strip():
            raise ValueError(f"Invalid metadata row {line}")
        filename, transcript = row
        source = (destination / filename).resolve(strict=True)
        if not source.is_relative_to(destination) or not source.is_file():
            raise ValueError(f"Invalid audio path at row {line}: {filename}")
        if Path(filename).suffix.lower() != ".wav" or not is_training_wav(source):
            stem = hashlib.sha256(filename.encode()).hexdigest()[:16]
            target = destination / "wav" / f"local-{stem}.wav"
            convert_wav(source, target)
            filename = target.relative_to(destination).as_posix()
            changed = True
        rows.append((filename, transcript))
    if not rows:
        raise ValueError("Dataset is empty")
    if changed:
        write_metadata(metadata, rows, original)
    return len(rows)


def extract(config, base_url, output):
    name, lang = config["name"], config["lang"]
    for value in (name, lang):
        if value in ("", ".", "..") or "/" in value or "\\" in value:
            raise ValueError("Invalid name or language in instruction file")
    destination = output / name / lang
    destination.mkdir(parents=True, exist_ok=True)
    metadata = destination / "metadata.csv"
    if metadata.exists():
        return convert_dataset(metadata)
    page = urljoin(base_url.rstrip("/") + "/", config["url_path"].lstrip("/"))
    parser = VoiceLines()
    parser.feed(fetch(page).decode("utf-8"))
    if not parser.lines:
        raise ValueError(f"No voice lines found at {page}")
    rows = []
    seen = set()
    for link, transcript in parser.lines:
        url = urljoin(page, link)
        if url in seen:
            continue
        seen.add(url)
        stem = hashlib.sha256(url.encode()).hexdigest()[:16]
        target = destination / "wav" / f"{stem}.wav"
        if not is_training_wav(target):
            candidates = [destination / (stem + ext) for ext in (".wav", ".ogg", ".mp3")]
            existing = [path for path in candidates if path.is_file()]
            if len(existing) > 1:
                raise ValueError(f"Multiple existing files for {stem}")
            convert_wav(existing[0] if existing else fetch(url), target)
        rows.append((target.relative_to(destination).as_posix(), transcript))
    write_metadata(metadata, rows)
    return len(rows)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument(
        "instructions",
        nargs="*",
        type=Path,
        help="Instruction YAML files (default: all enabled files)",
    )
    args = arg.parse_args()
    base = settings(ROOT / "instructions/base.yaml")["base_url"]
    paths = args.instructions or sorted((ROOT / "instructions").glob("*.yaml"))
    failed = False
    for path in paths:
        config = settings(path)
        if config.get("enable") != "true":
            continue
        try:
            count = extract(config, base, OUTPUT)
            print(f"{config['name']} ({config['lang']}): {count} audio files")
        except (OSError, ValueError, KeyError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
