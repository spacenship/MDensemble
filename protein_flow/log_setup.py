"""One place to decide what a training log is allowed to say.

Both entry points call :func:`quiet_third_party_logging` right after their
``logging.basicConfig``: the trainer (``train.py``) and the isolated
downloader child (``protein_flow.data.shard_rotation._main``). Without it the
run's own progress lines are unreadable -- ``httpx`` logs one INFO record per
HTTP request, so a 200-shard chunk buries the handful of lines that matter
under several hundred ``HTTP Request: HEAD ... "HTTP/1.1 302 Found"``, and
that repeats for all 27 chunks.

Only INFO-level chatter is removed. Warnings and errors from the same
libraries still come through, because a retry, a 5xx or a checksum mismatch
is exactly what the log exists to show.

Stdlib only, deliberately: the downloader runs as a separate interpreter
precisely so that torch and h5py never enter its address space (see the
module docstring of ``shard_rotation``), so anything it imports on the way in
must stay light.
"""
from __future__ import annotations

import logging
import os

# Each of these emits at least one INFO line per HTTP request or per cached
# file. huggingface_hub is included for its per-download records; hf_xet is
# the Xet transfer backend behind them.
_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "filelock",
    "huggingface_hub",
    "hf_xet",
)


def quiet_third_party_logging(level: int = logging.WARNING) -> None:
    """Raise the floor on libraries that narrate every request.

    Also sets the two transformers/hub environment variables that suppress
    the ESM weight-loading progress bar and the LOAD REPORT table, which the
    in-graph ESM encoder would otherwise print once per rank on every start
    and every restart. ``setdefault`` so an explicit value from the launching
    shell still wins when someone is debugging a load.
    """
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(level)

    # Effective only while transformers is still unimported, which is why
    # this is called from the entry points rather than from the model: the
    # ESM encoder imports transformers lazily, at build time.
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
