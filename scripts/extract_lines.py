#!/usr/bin/env python3
"""Download Portal Wiki voice lines and their transcripts."""

import argparse
import csv
import hashlib
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = Path.home() / ".local/shared/apertrue-trainer/audio"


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
            self.stack.append({"text": [], "urls": [], "audio": False})
        elif self.stack and tag == "a":
            url = dict(attrs).get("href", "")
            if urlsplit(url).path.lower().endswith((".wav", ".ogg", ".mp3")):
                self.stack[-1]["audio"] = True
                if url not in self.stack[-1]["urls"]:
                    self.stack[-1]["urls"].append(url)

    def handle_data(self, data):
        if self.stack and not self.stack[-1]["audio"]:
            self.stack[-1]["text"].append(data)

    def handle_endtag(self, tag):
        if tag == "li" and self.stack:
            item = self.stack.pop()
            text = " ".join("".join(item["text"]).split()).strip(' |"“”')
            if text:
                self.lines.extend((url, text) for url in item["urls"])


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


def extract(config, base_url, output):
    name, lang = config["name"], config["lang"]
    for value in (name, lang):
        if value in ("", ".", "..") or "/" in value or "\\" in value:
            raise ValueError("Invalid name or language in instruction file")
    page = urljoin(base_url.rstrip("/") + "/", config["url_path"].lstrip("/"))
    parser = VoiceLines()
    parser.feed(fetch(page).decode("utf-8"))
    if not parser.lines:
        raise ValueError(f"No voice lines found at {page}")
    destination = output / name / lang
    destination.mkdir(parents=True, exist_ok=True)
    metadata = destination / "metadata.csv"
    if metadata.exists():
        raise FileExistsError(f"Metadata already exists: {metadata}")
    rows = []
    seen = set()
    for link, transcript in parser.lines:
        url = urljoin(page, link)
        if url in seen:
            continue
        seen.add(url)
        stem = hashlib.sha256(url.encode()).hexdigest()[:16]
        candidates = [destination / (stem + ext) for ext in (".wav", ".ogg", ".mp3")]
        existing = [path for path in candidates if path.exists()]
        if len(existing) > 1:
            raise ValueError(f"Multiple existing files for {stem}")
        if existing:
            target = existing[0]
        else:
            data = fetch(url)
            suffix = audio_extension(data[:12])
            target = destination / (stem + suffix)
            with target.open("xb") as audio:
                audio.write(data)
        rows.append((target.name, transcript))
    with metadata.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="|", lineterminator="\n")
        writer.writerows(rows)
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
