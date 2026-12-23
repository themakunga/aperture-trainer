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
