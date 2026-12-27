"""Run Piper with the Silero VAD API used by its training dataset."""

import runpy
from importlib import import_module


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
    runpy.run_module("piper_tts.train", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
