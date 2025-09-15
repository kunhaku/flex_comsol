import time
from contextlib import contextmanager

@contextmanager
def timer(name=""):
    t0 = time.time()
    yield
    dt = time.time() - t0
    print(f"[TIMER] {name}: {dt:.3f}s")
