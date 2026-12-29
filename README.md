# Aperture Trainer

[![Quality](https://github.com/themakunga/aperture-trainer/actions/workflows/quality.yaml/badge.svg)](https://github.com/themakunga/aperture-trainer/actions/workflows/quality.yaml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

## Dependencies

- Python 3.10 or newer and GNU Make are required to extract voice lines and
  prepare training metadata. Extraction also requires `ffmpeg` on `PATH`.
- Development checks use pre-commit, pytest, pytest-cov, mypy and Ruff, as
  pinned in the development dependency group in `pyproject.toml`.
- Training requires `tmux`, a Python environment with the training components
  of [Piper](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md),
  PyTorch and its GPU backend. The notebook additionally requires Jupyter. These
  dependencies are not included in `requirements-dev.txt`.

### Install on macOS

With [Homebrew](https://brew.sh/), install Python, GNU Make and Git:

```sh
brew install python@3.12 make git
```

Homebrew provides GNU Make as `gmake`. Use `gmake` in the examples below, or
use macOS's `make` if the Xcode Command Line Tools are installed.

### Install on Linux

On Debian or Ubuntu, install Python, its virtual environment support, GNU Make
and Git:

```sh
sudo apt update
sudo apt install python3 python3-venv python3-pip make git
```

Python 3.10 or newer is required; use a distribution release that provides it.

### Use Nix flakes on macOS or Linux

With Nix installed and the `nix-command` and `flakes` experimental features
enabled, enter a temporary shell with Python, GNU Make and Git:

```sh
nix shell nixpkgs#python312 nixpkgs#gnumake nixpkgs#git
```

This uses the `nixpkgs` flake from the local registry; this repository does not
yet provide its own flake or lock these package versions. Run the following
commands inside the Nix shell when using this option.

### Install development dependencies

With [uv](https://docs.astral.sh/uv/) available, run this from the repository
directory to create the virtual environment and install the development group
from `pyproject.toml`:

```sh
make install
```

On macOS with Homebrew, run `gmake install PYTHON=python3.12` instead. Set
`VENV` to use a different virtual environment path. The runtime scripts do not
require these development packages; Piper and Jupyter must be provisioned
separately as described above.

## Extract voice lines

Run `make extract` to download all enabled sources in
`instructions/`, or select a character and language:

```sh
make dataset wheatley en
make dataset cave es
```

Character names correspond to the prefixes of instruction files; languages are
`en` and `es`. Disabled or empty instruction files are skipped.

Audio and `metadata.csv` are saved under
`~/.local/shared/apertrue-trainer/audio/<name>/<lang>/`. Metadata contains
pipe-separated audio paths and transcripts. Extraction writes mono, 16-bit
PCM WAV at 22,050 Hz, including when the source uses the wrong extension.
Run the same `make dataset <name> <lang>` command to convert an existing dataset
offline. It preserves source files and transcripts, adds converted clips under
`wav/`, and updates the CSV only after all clips are ready. Stop any training
using that dataset before converting it. Review transcripts and audio quality
before training.

To inspect an existing dataset without changing it, run:

```sh
make dataset-audit wheatley en
```

The audit reports unrecognized formats, mismatched extensions, and the combined
duration of WAV files it can inspect. It exits with an error when it finds an
issue. A format mismatch alone does not prove that the audio is unusable or that
it caused poor voice quality. Review audio and transcripts separately; do not
modify files used by a running training process.

## Train a Piper voice

Provision the Piper training environment, including its compiled monotonic
alignment extension, using the linked upstream instructions. Its Python must
support `python -m piper_tts.train fit`. On macOS, PyTorch must report MPS
available; on Linux, it must report CUDA available. Linux training requires a
compatible NVIDIA GPU and CUDA-enabled PyTorch. The script fails if the GPU is
unavailable.

### Start training

First set `TRAIN_PYTHON` in your shell to the Python executable in your Piper
training environment. Replace the example path with your actual path. This
setting applies to training, checkpoint recovery and export.

On Linux, verify that Piper and CUDA are available:

```sh
export TRAIN_PYTHON=/path/to/piper-venv/bin/python
"$TRAIN_PYTHON" -c 'import piper_tts.train, torch; print("CUDA:", torch.cuda.is_available())'
```

On macOS, verify Piper and the Metal-backed MPS device:

```sh
export TRAIN_PYTHON=/path/to/piper-venv/bin/python
make train-check-mps
```

The applicable GPU check must print `True`. The export lasts for the current
shell session; set it again in a new terminal. Then run these commands from the
repository root. This example trains Wheatley in Spanish; replace
`wheatley es` with another enabled character and language.

```sh
make dataset wheatley es
# Review the audio and metadata before starting training.
make train wheatley es
make train-status wheatley es
make train-logs wheatley es
```

Run `make dataset <name> <lang>` to prepare the WAV files before training. Piper's
preprocessing cache is keyed by the metadata so it rebuilds after conversion.
If Piper is installed in the Python environment used by `make`,
you can start with `make train wheatley es` without `TRAIN_PYTHON`.

`TRAIN_PYTHON` selects the Python containing Piper; it defaults to the Python
running the script. The launcher supports Silero versions that expose
`process_samples` for silence detection. Set `PIPER_TRIM_SILENCE=false` to
keep the original silence in the audio. `train-logs` follows the log until Ctrl-C, which does not
stop training. The command runs Piper in a detached `tmux` session. Pause and
resume the live process, or stop it with:

```sh
make train-pause wheatley es
make train-resume wheatley es
make train-stop wheatley es
```

The launcher estimates total epochs from the mean clip duration, targeting about
150 vocoder passes with Piper's 8,192-sample training windows. It measures source
audio before silence trimming and uses `ffprobe` for older compressed datasets.
The estimate provides a starting budget. Use validation and listening samples
to decide when to stop. The same total includes epochs already completed when
resuming a checkpoint. The launcher logs the limit. Set `PIPER_MAX_EPOCHS` to
override the total or `-1` to train without a limit.

`train-logs` estimates both epoch and training time from the current batch rate.
Validation and checkpoint writes can add time.

Pausing retains the process and its memory; it does not survive a reboot.
Piper writes checkpoints at epoch boundaries. After stopping or restarting the
computer, `train-resume` restores the latest `last.ckpt`, including the
optimizer; work since that checkpoint is lost. It fails if no checkpoint
exists. `train` also resumes an existing checkpoint. A new run starts from
scratch unless `PIPER_BASE_CHECKPOINT` points to a compatible Piper checkpoint;
that variable is only used when there is no existing run checkpoint.

Export the latest checkpoint after stopping or completing training:

```sh
make train-export wheatley es
```

The export writes `model.onnx` and `model.onnx.json` under
`models/<character>/<language>/` in the Aperture-TTS checkout. It checks
`../Aperture-TTS` and `../aperture/aperture-tts`. Set `APERTURE_TTS_DIR` if the
checkout is elsewhere. The repository must already exist, and existing model
files are not overwritten.
These local model files are ignored by Git; export does not publish a release
or install the voice on other machines. For versioned distribution, follow the
release process in the `Aperture-TTS-models` repository.

Training checkpoints, configuration and cache live under
`~/.local/shared/apertrue-trainer/training/<name>/<lang>/`. Console logs are
written to the ignored `logs/` directory in this repository.

### Train from Jupyter or Colab

Open `training.ipynb` with a kernel that has Piper's training dependencies and
select a dataset containing `metadata.csv`. Use the notebook's configuration
cell to set the repository location, voice, dataset, and run directory.
The notebook trainer was tested with Piper 1.9.2.
On Colab, select a GPU runtime and run the dependency cell once per runtime.
It installs Piper's training dependencies and compiles the alignment extension
for the kernel's Python. Use the Google Drive option for the run directory so
checkpoints survive runtime replacement. The Colab preprocessing cache uses
local runtime storage.

To upload a prepared dataset and its Colab notebook to Google Drive, run
`make dataset-drive wheatley es`. This uses the configured rclone remote
`gdrive:` or `gd:`. Set `DRIVE_REMOTE` if your remote uses another name.
Open `Aperture Trainer/notebooks/wheatley_es/training.ipynb` from Drive in Colab.
The upload includes the trainer scripts and presets the selected voice and
Drive paths. Colab reads `Aperture Trainer/datasets/wheatley_es` and writes
checkpoints under `Aperture Trainer/runs/wheatley_es`. The Mac can train
independently with its own dataset and checkpoints. The uploader reuses
matching files and rejects changes to an existing Drive dataset.

The training cell uses the same epoch estimate as the CLI and keeps
`checkpoints/current.ckpt` and `checkpoints/previous.ckpt` in a fixed directory.
Each completed epoch saves a new full checkpoint before rotating the previous
one, so a save temporarily needs space for a third checkpoint. Rerun the cell
with the same dataset and run directory to resume, including optimizer state.
Use a separate run directory for each dataset, and run only one notebook
against each directory at a time.
