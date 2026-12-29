"""Upload a prepared dataset and its Colab notebook using rclone."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from extract_lines import OUTPUT, ROOT, settings
from train import validate_dataset

DRIVE_FOLDER = "Aperture Trainer"


def drive_remote(preferred):
    remotes = subprocess.check_output(["rclone", "listremotes"], text=True).splitlines()
    choices = [preferred] if preferred else ["gdrive:", "gd:"]
    for remote in choices:
        if remote in remotes:
            return remote
    raise ValueError("Configure an rclone Google Drive remote or set DRIVE_REMOTE")


def stage_notebook(instructions, destination):
    for directory in ("scripts", "instructions"):
        (destination / directory).mkdir(parents=True)
    for name in ("train.py", "extract_lines.py", "piper_fit.py", "checkpoint_rotation.py"):
        shutil.copy2(ROOT / "scripts" / name, destination / "scripts" / name)
    shutil.copy2(instructions, destination / "instructions" / instructions.name)
    notebook = json.loads((ROOT / "training.ipynb").read_text(encoding="utf-8"))
    parameters = next(
        cell for cell in notebook["cells"] if "parameters" in cell["metadata"].get("tags", [])
    )
    replacements = {
        "voice = ": f"voice = {json.dumps(instructions.stem)}\n",
        "use_colab_drive = ": "use_colab_drive = True\n",
    }
    for index, line in enumerate(parameters["source"]):
        for prefix in tuple(replacements):
            if line.startswith(prefix):
                parameters["source"][index] = replacements.pop(prefix)
                break
    if replacements:
        raise ValueError("Could not apply Colab defaults to the notebook")
    (destination / "training.ipynb").write_text(
        json.dumps(notebook, indent=1) + "\n", encoding="utf-8"
    )


def upload(instructions, remote):
    config = settings(instructions)
    name, lang = config["name"], config["lang"]
    if any(value in ("", ".", "..") or "/" in value or "\\" in value for value in (name, lang)):
        raise ValueError("Invalid name or language in instruction file")
    dataset = OUTPUT / name / lang
    validate_dataset(dataset)
    remote_root = f"{drive_remote(remote)}{DRIVE_FOLDER}"
    dataset_target = f"{remote_root}/datasets/{instructions.stem}"
    notebook_target = f"{remote_root}/notebooks/{instructions.stem}"
    with tempfile.TemporaryDirectory() as directory:
        stage = Path(directory)
        metadata = stage / "metadata.csv"
        shutil.copy2(dataset / metadata.name, metadata)
        with metadata.open(encoding="utf-8", newline="") as file:
            audio_paths = [Path(row[0]).as_posix() for row in csv.reader(file, delimiter="|")]
        if any(
            Path(path).is_absolute() or ".." in Path(path).parts or "\r" in path or "\n" in path
            for path in audio_paths
        ):
            raise ValueError("Audio paths must be relative and fit on one line")
        manifest = stage / "audio.txt"
        manifest.write_text("\n".join(dict.fromkeys(audio_paths)) + "\n", encoding="utf-8")
        notebook = stage / "notebook"
        stage_notebook(instructions, notebook)

        subprocess.run(
            [
                "rclone",
                "copy",
                str(dataset),
                dataset_target,
                "--files-from-raw",
                str(manifest),
                "--immutable",
                "--checksum",
                "--stats",
                "30s",
                "--stats-log-level",
                "NOTICE",
            ],
            check=True,
        )
        subprocess.run(
            [
                "rclone",
                "check",
                str(dataset),
                dataset_target,
                "--files-from-raw",
                str(manifest),
                "--one-way",
            ],
            check=True,
        )
        subprocess.run(
            [
                "rclone",
                "copyto",
                str(metadata),
                f"{dataset_target}/metadata.csv",
                "--immutable",
                "--checksum",
            ],
            check=True,
        )
        subprocess.run(["rclone", "copy", str(notebook), notebook_target, "--checksum"], check=True)
        subprocess.run(["rclone", "check", str(notebook), notebook_target, "--one-way"], check=True)
    print(f"Dataset: {dataset_target}")
    print(f"Notebook: {notebook_target}/training.ipynb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instructions", type=Path)
    parser.add_argument("--remote", default="")
    args = parser.parse_args()
    try:
        upload(args.instructions, args.remote)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Upload error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
