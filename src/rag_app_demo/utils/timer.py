import time
from contextlib import contextmanager


@contextmanager
def timed(label: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        print(f"⏱️ {label}: {time.perf_counter() - start:.2f}s")
