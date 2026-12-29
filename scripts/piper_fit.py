"""Run Piper with the Silero VAD API used by its training dataset."""

import logging
import runpy
import sys
from importlib import import_module
from pathlib import Path

from checkpoint_rotation import rolling_callback


def main():
    dataset = import_module("piper_tts.train.vits.dataset")
    detector = getattr(dataset, "SileroVoiceActivityDetector", None)
    # shortcut: alias the renamed method, remove once Piper calls process_samples.
    if (
        detector is not None
        and not hasattr(detector, "process_array")
        and hasattr(detector, "process_samples")
    ):
        detector.process_array = detector.process_samples
    if sys.argv[1:2] != ["--rolling-checkpoints"]:
        runpy.run_module("piper_tts.train", run_name="__main__", alter_sys=True)
        return

    directory = Path(sys.argv.pop(2))
    del sys.argv[1]
    piper = import_module("piper_tts.train.__main__")
    logging.basicConfig(level=logging.INFO)
    piper.allow_checkpoint_paths()
    piper.torch.backends.cuda.matmul.allow_tf32 = True
    piper.torch.backends.cudnn.allow_tf32 = True
    piper.VitsLightningCLI(
        piper.VitsModel,
        piper.VitsDataModule,
        trainer_defaults={"max_epochs": -1, "callbacks": [rolling_callback(directory)]},
        save_config_kwargs={"overwrite": True},
    )


if __name__ == "__main__":
    main()
