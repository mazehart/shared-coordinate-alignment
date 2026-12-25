"""Nonblocking per-task claims shared by both RAVEL workers."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import fcntl
from contextlib import contextmanager


@contextmanager
def claim(out, gpu1=False):
    out.mkdir(exist_ok=True, parents=True)
    # The first GPU 3 process predates task locks and owns the queue lock
    # until it finishes. Reserve its one assignment while that queue lives.
    if gpu1 and out.parts[-2:] == ('llama-8b', 'occupation'):
        with (out.parent.parent / 'queue.lock').open('a') as legacy:
            try:
                fcntl.flock(legacy, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
    with (out / 'task.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield not (out / 'completed.json').exists()
