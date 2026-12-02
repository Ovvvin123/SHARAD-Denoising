"""Start a training job with log files and keep Windows awake while it runs.

The normal sleep setting is restored when the job exits.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-dir', required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('training_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    forwarded = args.training_args[1:] if args.training_args[:1] == ['--'] else args.training_args
    if not forwarded:
        parser.error('Pass roi_training.train arguments after --')
    root = Path(__file__).resolve().parents[1]
    runtime = Path(args.runtime_dir).resolve(); runtime.mkdir(parents=True, exist_ok=True)
    stdout, stderr = runtime/(args.tag+'_stdout.log'), runtime/(args.tag+'_stderr.log')
    if stdout.exists() or stderr.exists():
        raise FileExistsError('Choose a fresh log tag')
    state = dict(status='starting', supervisor_pid=os.getpid(), command=[sys.executable, '-m', 'roi_training.train', *forwarded],
                 stdout=str(stdout), stderr=str(stderr), started_at=datetime.now(timezone.utc).isoformat())
    def publish():
        temp = runtime/'active.json.tmp'
        temp.write_text(json.dumps(state, indent=2), encoding='utf-8')
        os.replace(temp, runtime/'active.json')
    requested = False
    try:
        if sys.platform == 'win32':
            requested = bool(ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(0x80000001)))
        state['temporary_system_wake_request'] = requested
        with stdout.open('wb') as out, stderr.open('wb') as err:
            child = subprocess.Popen(state['command'], cwd=root, stdout=out, stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0,
                env={**os.environ, 'PYTHONUNBUFFERED': '1'})
            state.update(status='running', training_pid=child.pid); publish()
            (runtime/'train.pid').write_text(str(child.pid), encoding='ascii')
            returncode = child.wait()
        state.update(status='exited' if returncode == 0 else 'failed', returncode=returncode,
                     ended_at=datetime.now(timezone.utc).isoformat())
        publish()
        return returncode
    finally:
        if requested:
            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(0x80000000))


if __name__ == '__main__':
    raise SystemExit(main())
