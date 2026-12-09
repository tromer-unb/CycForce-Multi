"""Optional process-parallel CPU descriptors and CUDA tensor operations."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from .topology import use_topology

def _call(task):
    fn, args, kwargs, topology = task
    # Prevent nested BLAS oversubscription in descriptor processes.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1), use_topology(topology):
        return fn(*args, **kwargs)

def task(fn, *args, **kwargs):
    return fn, args, kwargs

class Execution:
    def __init__(self, device="cpu", workers=1, topology="python"):
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer")
        if topology not in ("python","compiled","compiled_parallel","cuda","cuda_neighbors","cuda_resident"):
            raise ValueError("topology must be python, compiled, compiled_parallel, cuda, cuda_neighbors or cuda_resident")
        if topology in ("cuda","cuda_neighbors","cuda_resident") and (device!="cuda" or workers!=1):
            raise ValueError("CUDA topology requires device=cuda and workers=1")
        if topology=="compiled_parallel" and workers!=1:
            raise ValueError("Use workers=1 with compiled_parallel to avoid nested oversubscription")
        self.topology=topology
        self.device = device
        self.workers = workers
        self._pool = None
        self._xp = None

    def gather(self, *tasks):
        if self.workers == 1 or len(tasks) == 1:
            with use_topology(self.topology):
                return [fn(*args, **kwargs) for fn, args, kwargs in tasks]
        if self._pool is None:
            # Spawn is safe even when the parent has initialized CUDA.
            self._pool = ProcessPoolExecutor(max_workers=self.workers,
                                              mp_context=mp.get_context("spawn"))
        return list(self._pool.map(_call, [(*t,self.topology) for t in tasks]))

    @property
    def xp(self):
        if self.device == "cpu":
            return np
        if self._xp is None:
            try:
                import cupy as cp
                if cp.cuda.runtime.getDeviceCount() < 1:
                    raise RuntimeError("No CUDA device visible")
                cp.cuda.Device(0).use()
            except Exception as exc:
                raise RuntimeError("CUDA requested but unavailable; install a compatible CuPy/CUDA runtime") from exc
            self._xp = cp
        return self._xp

    def host(self, array):
        return np.asarray(array) if self.device == "cpu" else self.xp.asnumpy(array)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
