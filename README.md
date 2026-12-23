# Aperture Trainer

[![Quality](https://github.com/themakunga/aperture-trainer/actions/workflows/quality.yaml/badge.svg)](https://github.com/themakunga/aperture-trainer/actions/workflows/quality.yaml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

## Extract voice lines

Run `python3 scripts/extract_lines.py` to download all enabled sources in
`instructions/`, or pass instruction files to select them:

```sh
python3 scripts/extract_lines.py instructions/wheatley_en.yaml
```

Audio and `metadata.csv` are saved under
`~/.local/shared/apertrue-trainer/audio/<name>/<lang>/`. Metadata contains
pipe-separated audio filenames and wiki transcripts. Existing audio is reused;
an existing metadata file is never overwritten. Review transcripts and audio
quality before training. The original audio format is preserved.
