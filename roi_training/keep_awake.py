"""Run a Python module while asking Windows not to go to sleep when idle.

  python -m roi_training.keep_awake roi_training.train_n2n --manifest ... --out_dir ...

Same request as roi_training.launch, for any module. It ends with the process. The display
may still turn off, and closing the lid or choosing Sleep still puts the machine to sleep.
"""
from __future__ import annotations

import ctypes
import runpy
import sys

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0].startswith('-'):
        raise SystemExit('usage: python -m roi_training.keep_awake <module> [arguments of that module]')
    requested = False
    if sys.platform == 'win32':
        requested = bool(ctypes.windll.kernel32.SetThreadExecutionState(
            ctypes.c_uint32(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)))
    print(f"keep_awake: temporary wake request {'active' if requested else 'not available'}; running {argv[0]}",
          flush=True)
    previous = sys.argv
    sys.argv = argv
    try:
        runpy.run_module(argv[0], run_name='__main__', alter_sys=True)
    finally:
        sys.argv = previous
        if requested:
            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(ES_CONTINUOUS))


if __name__ == '__main__':
    main()
