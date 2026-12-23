#!/usr/bin/env python3
"""Run Piper training in a detached tmux session."""

import argparse
import csv
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from extract_lines import OUTPUT, settings

ROOT = Path(__file__).resolve().parent.parent
WORK = Path.home() / ".local/shared/apertrue-trainer/training"


def checkpoint(directory):
    files = list(directory.glob("lightning_logs/version_*/checkpoints/last.ckpt"))
    return max(files, key=lambda path: path.stat().st_mtime_ns) if files else None


def validate_dataset(dataset):
    with (dataset / "metadata.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file, delimiter="|"))
    if not rows:
        raise ValueError("Dataset is empty")
    for row in rows:
        if len(row) != 2 or not row[1].strip():
            raise ValueError("Invalid metadata row")
        audio = (dataset / row[0]).resolve(strict=True)
        if not audio.is_relative_to(dataset.resolve()) or not audio.is_file():
            raise ValueError(f"Invalid audio path: {row[0]}")


def accelerator(system, python):
    if system == "Darwin":
        device, expression = "mps", "torch.backends.mps.is_available()"
    elif system == "Linux":
        device, expression = "cuda", "torch.cuda.is_available()"
    else:
        raise ValueError(f"Unsupported operating system: {system}")
    check = f"import piper_tts.train, torch; assert {expression}, '{device} GPU unavailable'"
    subprocess.run([python, "-c", check], check=True)
    return device


def tmux(*args, check=True):
    return subprocess.run(["tmux", *args], check=check, capture_output=True, text=True)


def export_model(run, key, python, repo):
    last = checkpoint(run)
    if not last:
        raise ValueError("No checkpoint to export")
    config_path = run / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not (repo / ".git").exists():
        raise ValueError(f"Aperture-TTS repository not found: {repo}")
    character, language = key.rsplit("_", 1)
    destination = repo / "models" / character / language
    model, model_config = destination / "model.onnx", destination / "model.onnx.json"
    if model.exists() or model_config.exists():
        raise FileExistsError(f"Export already exists: {model} or {model_config}")
    with tempfile.TemporaryDirectory(dir=run) as directory:
        temporary_model = Path(directory) / "model.onnx"
        subprocess.run(
            [
                python,
                "-m",
                "piper_tts.train.export_onnx",
                "--checkpoint",
                str(last),
                "--output-file",
                str(temporary_model),
            ],
            check=True,
        )
        destination.mkdir(parents=True, exist_ok=True)
        created = []
        try:
            for source, target in ((temporary_model, model), (config_path, model_config)):
                with source.open("rb") as source_file, target.open("xb") as target_file:
                    created.append(target)
                    shutil.copyfileobj(source_file, target_file)
        except OSError:
            for path in created:
                path.unlink()
            raise
    return model, model_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "train",
            "train-pause",
            "train-resume",
            "train-stop",
            "train-status",
            "train-logs",
            "train-export",
        ],
    )
    parser.add_argument("instructions", type=Path)
    args = parser.parse_args()
    config = settings(args.instructions)
    if config.get("enable") != "true":
        raise ValueError("Instruction file is empty or disabled")
    name, lang = config["name"], config["lang"]
    if any(value in ("", ".", "..") or "/" in value or "\\" in value for value in (name, lang)):
        raise ValueError("Invalid name or language")
    key = args.instructions.stem
    if not all(c.isalnum() or c in "_-" for c in key):
        raise ValueError("Invalid instruction filename")
    session = f"aperture-{key}"
    dataset = OUTPUT / name / lang
    run = WORK / name / lang
    log = ROOT / "logs" / f"{key}.log"
    running = tmux("has-session", "-t", f"={session}", check=False).returncode == 0

    if args.action == "train-export":
        python = os.environ.get("TRAIN_PYTHON", sys.executable)
        repo = Path(os.environ.get("APERTURE_TTS_DIR", ROOT.parent / "Aperture-TTS")).expanduser()
        model, model_config = export_model(run, key, python, repo)
        print(f"Exported {model} and {model_config}")
        return

    if args.action == "train-logs":
        os.execvp("tail", ["tail", "-n", "100", "-f", str(log)])
    if args.action == "train-status":
        print(
            f"Session: {'present' if running else 'not running'}; log: {log}; checkpoint: {checkpoint(run) or 'none'}"
        )
        return
    if args.action in ("train-pause", "train-stop"):
        if not running:
            raise ValueError("No training session is running")
        if args.action == "train-stop":
            pid = int(tmux("display-message", "-p", "-t", f"={session}", "#{pane_pid}").stdout)
            os.kill(pid, signal.SIGCONT)
            tmux("send-keys", "-t", f"={session}", "C-c")
        else:
            pid = int(tmux("display-message", "-p", "-t", f"={session}", "#{pane_pid}").stdout)
            os.kill(pid, signal.SIGSTOP)
        return
    if running:
        if args.action != "train-resume":
            raise ValueError("Training session already exists; use train-resume if paused")
        pid = int(tmux("display-message", "-p", "-t", f"={session}", "#{pane_pid}").stdout)
        os.kill(pid, signal.SIGCONT)
        return
    validate_dataset(dataset)
    last = checkpoint(run)
    if args.action == "train-resume" and not last:
        raise ValueError("No saved checkpoint to resume")
    python = os.environ.get("TRAIN_PYTHON", sys.executable)
    device = accelerator(platform.system(), python)
    run.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        python,
        "-u",
        "-m",
        "piper_tts.train",
        "fit",
        "--trainer.accelerator",
        device,
        "--trainer.devices",
        "1",
        "--trainer.default_root_dir",
        str(run),
        "--data.voice_name",
        key,
        "--data.csv_path",
        str(dataset / "metadata.csv"),
        "--data.audio_dir",
        str(dataset),
        "--data.espeak_voice",
        {"en": "en-us", "es": "es"}[lang[-2:].lower()],
        "--data.cache_dir",
        str(run / "cache"),
        "--data.config_path",
        str(run / "config.json"),
        "--data.batch_size",
        "8",
        "--model.sample_rate",
        "22050",
    ]
    if last:
        command += ["--ckpt_path", str(last)]
    elif base := os.environ.get("PIPER_BASE_CHECKPOINT"):
        base_path = Path(base).expanduser().resolve(strict=True)
        if not base_path.is_file():
            raise ValueError(f"Invalid base checkpoint: {base_path}")
        command += ["--model.warmstart_ckpt", str(base_path)]
    shell_command = f"exec {shlex.join(command)} >> {shlex.quote(str(log))} 2>&1"
    tmux("new-session", "-d", "-s", session, shell_command)
    print(f"Started {session}; log: {log}; checkpoint: {last or 'none'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Training error: {error}", file=sys.stderr)
        sys.exit(1)
