import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # runs are already parallel; more threads only reserve memory
from .cli import main

if __name__ == "__main__":
    main()
