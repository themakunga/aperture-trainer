"""Keep the latest two completed Lightning checkpoints."""

from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any

PENDING_CHECKPOINT = ".pending.ckpt"


def rotate_checkpoint(current, save):
    previous = current.with_name("previous.ckpt")
    pending = current.with_name(PENDING_CHECKPOINT)
    pending.unlink(missing_ok=True)
    try:
        save(str(pending))
        if current.exists():
            current.replace(previous)
        pending.replace(current)
    finally:
        pending.unlink(missing_ok=True)


def rolling_callback(directory):
    checkpoint_class: Any = import_module("lightning.pytorch.callbacks").ModelCheckpoint

    class RollingCheckpoint(checkpoint_class):
        def _save_checkpoint(self, trainer, filepath):
            rotate_checkpoint(Path(filepath), partial(super()._save_checkpoint, trainer))
            self._last_checkpoint_saved = filepath
            print(f"Epoch {trainer.current_epoch + 1}: saved {filepath}", flush=True)

    return RollingCheckpoint(
        dirpath=directory,
        filename="current",
        monitor=None,
        save_top_k=1,
        every_n_epochs=1,
        enable_version_counter=False,
    )
