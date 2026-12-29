#!/usr/bin/env python3
"""Run Piper training in tmux or in a notebook."""

import argparse
import csv
import fcntl
import hashlib
import math
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import wave
from datetime import timedelta
from pathlib import Path

from checkpoint_rotation import PENDING_CHECKPOINT
from extract_lines import OUTPUT, SAMPLE_RATE, audio_extension, settings

ROOT = Path(__file__).resolve().parent.parent
WORK = Path.home() / ".local/shared/apertrue-trainer/training"
VOCODER_TARGET_PASSES = 150
SEGMENT_SIZE = 8192
EPOCH_PROGRESS = re.compile(r"^Epoch (\d+):.*?\[(\d+(?::\d+){1,2})<(\d+(?::\d+){1,2})(?=[,\]])")
TERMINAL_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def checkpoint(directory):
    files = list(directory.glob("lightning_logs/version_*/checkpoints/last.ckpt"))
    return max(files, key=lambda path: path.stat().st_mtime_ns) if files else None


def validate_dataset(dataset, audio_dir=None):
    dataset = dataset.resolve()
    audio_dir = audio_dir or dataset
    with (dataset / "metadata.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file, delimiter="|"))
    if not rows:
        raise ValueError("Dataset is empty")
    audio_files = []
    for row in rows:
        if len(row) != 2 or not row[1].strip():
            raise ValueError("Invalid metadata row")
        audio = (audio_dir / row[0]).resolve(strict=True)
        if not audio.is_relative_to(audio_dir) or not audio.is_file():
            raise ValueError(f"Invalid audio path: {row[0]}")
        audio_files.append(audio)
    return audio_files


def audio_duration(path):
    try:
        with wave.open(str(path), "rb") as audio:
            seconds = audio.getnframes() / audio.getframerate()
    except (wave.Error, EOFError):
        try:
            with path.open("rb") as source:
                audio_format = audio_extension(source.read(12))[1:]
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-f",
                    audio_format,
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=duration",
                    "-of",
                    "csv=p=0",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            seconds = float(probe.stdout)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            raise ValueError(
                f"Could not measure {path}; run make dataset to prepare WAV files"
            ) from error
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Invalid audio duration: {path}")
    return seconds


def estimate_epochs(audio_files):
    # shortcut: use source durations, measure preprocessed audio if silence trimming changes them materially.
    mean_samples = (
        sum(audio_duration(path) for path in audio_files) * SAMPLE_RATE / len(audio_files)
    )
    return math.ceil(VOCODER_TARGET_PASSES * mean_samples / SEGMENT_SIZE)


def audit_dataset(dataset):
    validate_dataset(dataset)
    with (dataset / "metadata.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file, delimiter="|"))
    issues = 0
    seconds = 0.0
    measured = 0
    for row in rows:
        audio = dataset / row[0]
        try:
            with audio.open("rb") as source:
                detected = audio_extension(source.read(12))
        except ValueError:
            print(f"Unrecognized audio format: {row[0]}")
            issues += 1
            continue
        if detected != audio.suffix.lower():
            print(f"Format mismatch: {row[0]} contains {detected} audio")
            issues += 1
        if detected == ".wav":
            try:
                with wave.open(str(audio), "rb") as source:
                    seconds += source.getnframes() / source.getframerate()
                    measured += 1
            except (wave.Error, EOFError):
                print(f"Could not inspect WAV duration: {row[0]}")
                issues += 1
    print(
        f"Clips: {len(rows)}; WAV duration: {seconds / 3600:.2f} hours ({measured} measured); issues: {issues}"
    )
    return issues


def configured_epoch_limit(config):
    limit = re.search(r"^  max_epochs: (-?\d+)$", config, re.M)
    return int(limit[1]) if limit else None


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


def duration_seconds(duration):
    return sum(int(part) * 60**index for index, part in enumerate(reversed(duration.split(":"))))


def log_progress(line, max_epochs):
    line = TERMINAL_ESCAPE.sub("", line).rstrip("\r\n")
    progress = EPOCH_PROGRESS.match(line)
    if not progress:
        return line
    epoch = int(progress[1])
    elapsed, remaining = progress.group(2, 3)
    eta = f" | Epoch ETA: {remaining}"
    if max_epochs is not None and max_epochs > epoch:
        remaining_seconds = duration_seconds(remaining)
        epoch_seconds = duration_seconds(elapsed) + remaining_seconds
        total_seconds = remaining_seconds + (max_epochs - epoch - 1) * epoch_seconds
        eta += f" | Training ETA: {timedelta(seconds=total_seconds)}"
    elif max_epochs == -1:
        eta += " | Training: open-ended"
    return f"{line}{eta}"


def follow_training_log(log, run):
    with subprocess.Popen(
        ["tail", "-n", "100", "-f", str(log)],
        stdout=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    ) as tail:
        assert tail.stdout is not None
        tail.stdout.reconfigure(newline="")
        epoch = None
        max_epochs = None
        previous = None
        try:
            for line in tail.stdout:
                progress = EPOCH_PROGRESS.match(line)
                if progress and progress[1] != epoch:
                    epoch = progress[1]
                    configs = run.glob("lightning_logs/version_*/config.yaml")
                    config = max(configs, key=lambda path: path.stat().st_mtime_ns, default=None)
                    text = config.read_text(encoding="utf-8") if config else ""
                    max_epochs = configured_epoch_limit(text)
                record = log_progress(line, max_epochs)
                if record and record != previous:
                    print(record, flush=True)
                    previous = record
            if status := tail.wait():
                raise SystemExit(status)
        except (KeyboardInterrupt, BrokenPipeError):
            return
        finally:
            if tail.poll() is None:
                tail.terminate()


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
        environment = dict(os.environ)
        environment.setdefault("NUMBA_CACHE_DIR", str(run / "numba-cache"))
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
            env=environment,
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


def export_repository():
    if path := os.environ.get("APERTURE_TTS_DIR"):
        return Path(path).expanduser()
    sibling = ROOT.parent / "Aperture-TTS"
    nested = ROOT.parent / "aperture" / "aperture-tts"
    for repo in (sibling, nested):
        if (repo / ".git").exists():
            return repo
    raise FileNotFoundError(
        f"Aperture-TTS checkout not found at {sibling} or {nested}; set APERTURE_TTS_DIR"
    )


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
            "dataset-audit",
        ],
    )
    parser.add_argument("instructions", type=Path)
    parser.add_argument(
        "--foreground", action="store_true", help="Train with two rolling checkpoints"
    )
    parser.add_argument("--dataset", type=Path, help="Notebook dataset directory")
    parser.add_argument(
        "--audio-dir", type=Path, help="Notebook audio root if separate from the CSV"
    )
    parser.add_argument(
        "--run-dir", type=Path, help="Notebook checkpoint and configuration directory"
    )
    parser.add_argument("--cache-dir", type=Path, help="Notebook preprocessing cache directory")
    args = parser.parse_args()
    if args.foreground:
        if args.action != "train" or not args.run_dir:
            parser.error("--foreground requires train and --run-dir")
    elif args.dataset or args.audio_dir or args.run_dir or args.cache_dir:
        parser.error("Notebook path options require --foreground")
    config = settings(args.instructions)
    if config.get("enable") != "true" and not (args.foreground and args.dataset):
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
    if args.foreground:
        output = args.run_dir.expanduser().resolve()
        if output == run.resolve() or (output / "lightning_logs").exists():
            raise ValueError("Choose a separate run directory for the notebook")
        output.mkdir(parents=True, exist_ok=True)
        cache = (args.cache_dir or output).expanduser().resolve()
        lock_name = hashlib.sha256(os.fsencode(output)).hexdigest()[:16]
        lock_path = Path(tempfile.gettempdir()) / f"aperture-train-{os.getuid()}-{lock_name}.lock"
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Training is already using {output}") from error
            slots = output / "checkpoints"
            (slots / PENDING_CHECKPOINT).unlink(missing_ok=True)
            last = next(
                (
                    path
                    for path in (slots / "current.ckpt", slots / "previous.ckpt")
                    if path.is_file()
                ),
                None,
            )
            launch_training(
                key,
                lang,
                (args.dataset or dataset).expanduser().resolve(),
                output,
                last,
                audio_dir=args.audio_dir.expanduser().resolve() if args.audio_dir else None,
                cache=cache,
                lock_fd=lock.fileno(),
            )
        return
    if args.action == "dataset-audit":
        if audit_dataset(dataset):
            raise ValueError("Dataset audit found issues; source files were not changed")
        return
    if args.action == "train-export":
        python = os.environ.get("TRAIN_PYTHON", sys.executable)
        model, model_config = export_model(run, key, python, export_repository())
        print(f"Exported {model} and {model_config}")
        return

    if args.action == "train-logs":
        follow_training_log(log, run)
        return
    running = tmux("has-session", "-t", f"={session}", check=False).returncode == 0
    if args.action == "train-status":
        print(
            f"Session: {'present' if running else 'not running'}; log: {log}; checkpoint: {checkpoint(run) or 'none'}"
        )
        return
    if running:
        if args.action not in ("train-pause", "train-resume", "train-stop"):
            raise ValueError("Training session already exists; use train-resume if paused")
        pane = f"={session}:"
        pid = tmux("display-message", "-p", "-t", pane, "#{pane_pid}").stdout.strip()
        if not pid.isdecimal() or int(pid) <= 1:
            raise ValueError(f"No training pane found in {session}")
        os.kill(int(pid), signal.SIGSTOP if args.action == "train-pause" else signal.SIGCONT)
        if args.action == "train-stop":
            tmux("send-keys", "-t", pane, "C-c")
        return
    if args.action in ("train-pause", "train-stop"):
        raise ValueError("No training session is running")
    last = checkpoint(run)
    if args.action == "train-resume" and not last:
        raise ValueError("No saved checkpoint to resume")
    launch_training(key, lang, dataset, run, last, detached=(session, log))


def launch_training(
    key, lang, dataset, run, last, *, audio_dir=None, cache=None, lock_fd=None, detached=None
):
    audio_files = validate_dataset(dataset, audio_dir)
    trim_silence = os.environ.get("PIPER_TRIM_SILENCE", "true")
    if trim_silence not in ("true", "false"):
        raise ValueError("PIPER_TRIM_SILENCE must be true or false")
    python = os.environ.get("TRAIN_PYTHON", sys.executable)
    base_path = None
    if not last and (base := os.environ.get("PIPER_BASE_CHECKPOINT")):
        base_path = Path(base).expanduser().resolve(strict=True)
        if not base_path.is_file():
            raise ValueError(f"Invalid base checkpoint: {base_path}")
    override = os.environ.get("PIPER_MAX_EPOCHS")
    max_epochs = int(override) if override is not None else estimate_epochs(audio_files)
    if max_epochs != -1 and max_epochs < 1:
        raise ValueError("PIPER_MAX_EPOCHS must be a positive integer or -1")
    device = accelerator(platform.system(), python)
    run.mkdir(parents=True, exist_ok=True)
    cache = cache or run
    cache.mkdir(parents=True, exist_ok=True)
    numba_cache = os.environ.get("NUMBA_CACHE_DIR", str(cache / "numba-cache"))
    # Piper keys audio by row and text, so paths and trimming must scope the cache.
    cache_key = hashlib.sha256((dataset / "metadata.csv").read_bytes())
    if not detached:
        cache_key.update(os.fsencode(audio_dir or dataset))
    dataset_id = cache_key.hexdigest()[:16]
    command = [
        python,
        "-u",
        str(ROOT / "scripts" / "piper_fit.py"),
    ]
    if not detached:
        command += ["--rolling-checkpoints", str(run / "checkpoints")]
    command += [
        "fit",
        "--trainer.accelerator",
        device,
        "--trainer.devices",
        "1",
        "--trainer.max_epochs",
        str(max_epochs),
        "--trainer.default_root_dir",
        str(run),
        "--data.voice_name",
        key,
        "--data.csv_path",
        str(dataset / "metadata.csv"),
        "--data.audio_dir",
        str(audio_dir or dataset),
        "--data.espeak_voice",
        {"en": "en-us", "es": "es"}[lang[-2:].lower()],
        "--data.cache_dir",
        str(cache / f"cache-{dataset_id}-trim-{trim_silence}"),
        "--data.trim_silence",
        trim_silence,
        "--data.config_path",
        str(run / "config.json"),
        "--data.batch_size",
        "8",
        "--model.sample_rate",
        str(SAMPLE_RATE),
        "--model.segment_size",
        str(SEGMENT_SIZE),
    ]
    if last:
        command += ["--ckpt_path", str(last)]
    elif base_path:
        command += ["--model.warmstart_ckpt", str(base_path)]
    limit = str(max_epochs) if max_epochs != -1 else "open-ended"
    if override is None:
        limit += f" (automatic, ~{VOCODER_TARGET_PASSES} vocoder passes)"
    if not detached:
        print(f"Training epoch limit: {limit}; checkpoint: {last or 'none'}", flush=True)
        os.set_inheritable(lock_fd, True)
        os.execvpe(
            python,
            [*command, "--trainer.logger", "false", "--trainer.enable_progress_bar", "false"],
            {**os.environ, "NUMBA_CACHE_DIR": numba_cache},
        )
        return

    session, log = detached
    log.parent.mkdir(parents=True, exist_ok=True)
    command = ["env", f"NUMBA_CACHE_DIR={numba_cache}", *command]
    log_path = shlex.quote(str(log))
    plan = shlex.quote(f"Training epoch limit: {limit}")
    shell_command = (
        f"printf '\\n%s\\n' {plan} >> {log_path} && exec {shlex.join(command)} >> {log_path} 2>&1"
    )
    tmux("new-session", "-d", "-s", session, shell_command)
    print(f"Started {session}; epoch limit: {limit}; log: {log}; checkpoint: {last or 'none'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Training error: {error}", file=sys.stderr)
        sys.exit(1)
