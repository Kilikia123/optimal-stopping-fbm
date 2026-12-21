"""One read-only path bank per H, shared by spawned workers and successive pilot ranges."""

import multiprocessing as mp
import os
import signal
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import Empty
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

import adapter
from experiments.policy import rolling_signatures


def drift_matrix(mu, order):
    """Row features transform as S_mu = S_0 @ A.T in iisignature word order."""
    matrix = np.eye(2 ** (order + 1) - 1)
    shear = np.array([[1.0, 0.0], [mu, 1.0]])
    level = np.ones((1, 1))
    for k in range(1, order + 1):
        level = np.kron(level, shear)
        block = slice(2**k - 1, 2 ** (k + 1) - 1)
        matrix[block, block] = level
    return matrix


def evaluate_projected(policy, base, paths, mu, cfg, matrix):
    # Contract with the small coefficient matrix before touching the large path bank.
    weights = policy.coefficients @ matrix
    gain = np.einsum("mjd,jd->mj", base, weights) + policy.intercepts
    stop = gain <= 0
    days = np.where(stop.any(axis=1), stop.argmax(axis=1), cfg.n_exercise)
    cols = cfg.history_steps + days * (cfg.n_fine // cfg.n_exercise)
    x = adapter.drifted(paths, mu, cfg)
    return x[np.arange(len(days)), cols], days


def _build_bank(cfg, h, seeds, execution, folder):
    bank = {}
    batch = execution["batch_size"]

    def allocate(name, shape):
        if folder is None:
            return np.empty(shape)
        return np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+", dtype=np.float64, shape=shape)

    for role, count in (("train", cfg.M_train), ("validation", execution["M_validation"]), ("test", cfg.M_test)):
        paths = adapter.simulate_paths(float(h), cfg.replace(M_train=count), seeds[role])[0]
        if folder is not None:
            shared = allocate(role, paths.shape)
            shared[:] = paths
            paths = shared
        bank[role] = paths
        engine = execution["engine"]
        if engine == "direct" or (engine == "projected" and role == "train"):
            continue
        base = allocate(role + "_base", (count, cfg.n_exercise, cfg.sig_dim))
        for i in range(0, count, batch):
            base[i : i + batch] = rolling_signatures(adapter.drifted(paths[i : i + batch], 0.0, cfg), cfg)
        bank[role + "_base"] = base
    return bank


@contextmanager
def _single_thread_spawn():
    # Accelerate on macOS reads VECLIB_MAXIMUM_THREADS before worker initialization.
    names = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ.update(dict.fromkeys(names, "1"))
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _init_worker(folder, settings, events, stop):
    global _worker
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    bank = {p.stem: np.load(p, mmap_mode="r") for p in folder.glob("*.npy")}
    _worker = (bank, settings, events, stop, threadpool_limits(limits=1, user_api="blas"))


def _work(item):
    from experiments.training import _run_node

    bank, settings, events, stop, _ = _worker

    def send(event):
        if stop.is_set():
            raise InterruptedError("Parent stopped the grid")
        if events is not None:
            events.put(event)

    _run_node(item, bank, *settings, progress=send)


class PathBank(ExitStack):
    """Lazy lifetime so a fully resumed H does not simulate or allocate anything."""

    def __init__(self):
        super().__init__()
        self.settings = None

    def run(self, pending, settings, progress):
        from experiments.training import _run_node

        cfg, directory, h, identity, execution, seeds, *_ = settings
        workers = execution["n_workers"]
        if self.settings is None:
            self.settings = settings
            if workers == 1:
                self.bank = _build_bank(cfg, h, seeds, execution, None)
                self.callback(self.bank.clear)
                if execution["engine"] != "direct":
                    self.enter_context(threadpool_limits(limits=1, user_api="blas"))
            else:
                folder = Path(self.enter_context(TemporaryDirectory(dir=directory)))
                _build_bank(cfg, h, seeds, execution, folder)
                context = mp.get_context("spawn")
                self.stop = context.Event()
                self.events = context.Queue() if progress else None
                if self.events is not None:
                    self.callback(self.events.close)
                self.pool = ProcessPoolExecutor(
                    workers,
                    mp_context=context,
                    initializer=_init_worker,
                    initargs=(folder, settings, self.events, self.stop),
                )
                self.callback(self.pool.shutdown, wait=True, cancel_futures=True)
        elif self.settings != settings:
            raise ValueError("A path bank cannot span different experiments or H values")
        if workers == 1:
            for item in pending:
                _run_node(item, self.bank, *settings, progress=progress)
            return
        # Bound outstanding work so interruption only has to drain a few nodes.
        items = iter(pending)
        futures = set()
        completed = 0

        def receive():
            nonlocal completed
            try:
                event = self.events.get(timeout=0.05)
            except Empty:
                return
            completed += event["stage"] == "node"
            progress(event)

        try:
            while True:
                while len(futures) < workers:
                    item = next(items, None)
                    if item is None:
                        break
                    with _single_thread_spawn():
                        futures.add(self.pool.submit(_work, item))
                if not futures:
                    break
                if self.events is not None:
                    receive()
                else:
                    wait(futures, return_when=FIRST_COMPLETED)
                for f in list(futures):
                    if f.done():
                        f.result()
                        futures.remove(f)
            if self.events is not None:
                # A queue feeder can lag behind the future. Flush all events before a range ends.
                while completed < len(pending):
                    receive()
        except BaseException:
            self.stop.set()
            if self.events is not None:
                while not all(f.done() for f in futures):
                    try:
                        self.events.get(timeout=0.05)
                    except Empty:
                        pass
            raise
