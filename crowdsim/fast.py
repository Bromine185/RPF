"""Compiled pair forces. Built on first use; without a C compiler, sim.py uses numpy instead."""
import ctypes, hashlib, os, shutil, subprocess, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _build():
    if os.environ.get("CROWDSIM_NUMPY"):          # force the reference version
        return None
    try:
        src = os.path.join(HERE, "fast.c")
        out = os.path.join(HERE, "_build", hashlib.sha256(open(src, "rb").read()).hexdigest()[:12] + ".so")
        if not os.path.exists(out):
            cc = shutil.which("cc")
            if not cc:
                return None
            os.makedirs(os.path.dirname(out), exist_ok=True)
            fd, tmp = tempfile.mkstemp(".so", dir=os.path.dirname(out))    # gcc on Windows adds .exe without a suffix
            os.close(fd)                              # Windows cannot move an open file
            subprocess.run([cc, "-O3", "-shared", "-fPIC", src, "-o", tmp, "-lm"], check=True, capture_output=True)
            os.replace(tmp, out)                  # safe when several workers build at once
        f = ctypes.CDLL(out).pair_forces
    except (OSError, subprocess.CalledProcessError):
        return None
    d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int64, np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")] + [d] * 8
    f.restype = ctypes.c_double
    return f


_kernel = _build()


def pair_forces(pairs, pos, vel, e, direction, r, F, mass, loop, by_heading=False):
    """Forces (n, 2), free space ahead (n,) and largest overlap; None if not compiled."""
    if _kernel is None:
        return None
    c = lambda a: np.ascontiguousarray(a, np.float64)
    f, gap = np.zeros((len(pos), 2)), np.full(len(pos), np.inf)
    P = np.array([F.cutoff, F.A, F.B, F.k, F.kappa, F.anisotropy, F.sidestep, mass, F.turn, F.follow_oncoming, loop, by_heading, F.same_way], float)
    worst = _kernel(len(pairs), np.ascontiguousarray(pairs, np.int64), c(pos), c(vel), c(e), c(direction), c(r), P, f, gap)
    return f, gap, worst
