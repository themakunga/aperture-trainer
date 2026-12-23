---
id: README
aliases: []
tags: []
created_at: 2026-12-23T00:00:48-0300
draft: false
updated_at: 2026-12-23T00:00:48-0300
---

# Aperture Trainer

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
