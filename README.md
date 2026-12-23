# Aperture Trainer

[![Quality](https://github.com/themakunga/aperture-trainer/actions/workflows/quality.yaml/badge.svg)](https://github.com/themakunga/aperture-trainer/actions/workflows/quality.yaml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

## Dependencies

- Python 3.10 or newer and GNU Make are required to extract voice lines and
  prepare training metadata. The scripts use only the Python standard library.
- Development checks use pre-commit, pytest, pytest-cov and mypy, as pinned in
  `requirements-dev.txt`. The development dependency group in `pyproject.toml`
  also includes Ruff.
- TTS training is not implemented yet. An Apple Silicon training environment
  using MLX and a compatible TTS trainer still needs to be selected, installed
  and validated; these are not current project dependencies.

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

From the repository directory, create a virtual environment and install the
versions in `requirements-dev.txt`:

```sh
make install
```

On macOS with Homebrew, run `gmake install PYTHON=python3.12` instead. The
runtime scripts do not require these development packages. The `install`
target does not install Ruff, which is listed in the separate development
dependency group in `pyproject.toml`.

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
pipe-separated audio filenames and wiki transcripts. Existing audio is reused;
an existing metadata file is never overwritten. Review transcripts and audio
quality before training. The original audio format is preserved.
