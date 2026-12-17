"""Opt-in, same-host VM tracer ownership for two rank workers. Linux only."""
import json
import logging
import os
import socket
import threading
import time
from contextlib import contextmanager, ExitStack
from ..evidence import valid
from . import samples

MAX_MS = 600


def endpoint(directory, rank):
    info = os.stat(directory, follow_symlinks=False)
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError('private job directory required')
    return os.path.join(directory, f'trace-{rank}.sock')


class Gate:
    """One exclusive owner per worker. Seal completed segments on the training thread."""
    def __init__(self, directory, scope, rank, *, cooldown_s=1., mode="vm"):
        if mode not in ("vm","sample"):
            raise ValueError("unknown collector")
        self.mode = mode
        if not scope or type(rank) is not int or rank not in (0,1) or not valid(cooldown_s):
            raise ValueError('invalid trace owner')
        self.path = endpoint(directory, rank)
        self.scope, self.rank, self.cooldown = scope, rank, cooldown_s
        self.last = self.closed = self.next = self.exposure = 0
        self.started = None
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def seal(self, segment):
        """Return milliseconds of possible exposure to publish as observer_ms."""
        with self.lock:
            if type(segment) is not int or segment <= self.closed:
                raise ValueError('non-monotone segment')
            self.closed = segment
            if self.started is not None:
                now = time.monotonic()
                self.exposure += now - self.started
                self.started = now
            ms, self.exposure = self.exposure * 1000, 0.
            return ms

    def __enter__(self):
        if os.getenv('PROBING_VM_TRACER') != '0' or os.getenv('PROBING_PPROF_SAMPLE_FREQ','0') != '0':
            raise RuntimeError('requires exclusive ownership and a tracer-off launch')
        import probing
        self.tracer = probing
        if self.mode == "sample":
            self.row = samples.publisher()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.sock.settimeout(.2)
        try:
            self.sock.bind(self.path)
            self.sock.listen(1)
        except OSError:
            self.sock.close()
            raise
        self.worker = threading.Thread(target=self._serve, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.sock.close()
        self.worker.join()
        os.unlink(self.path)

    def _serve(self):
        while not self.stop.is_set():
            try:
                conn, _ = self.sock.accept()
                with conn:
                    conn.settimeout(.1)
                    scope, rank, segment, end, mode = json.loads(conn.recv(1024))
                    if mode != self.mode or (scope, rank) != (self.scope, self.rank) or not valid(end):
                        continue
                    self._run(conn, segment, end)
            except (OSError, ValueError, TypeError, OverflowError):
                continue
            except Exception:
                logging.exception('VM activation unavailable')

    def _run(self, conn, segment, end):
        with self.lock:
            now = time.monotonic()
            if (type(segment) is not int or segment <= self.last or segment != self.closed or now < self.next
                    or not .005 < end - now <= MAX_MS / 1000 or self.stop.is_set()):
                return
            self.last, self.started = segment, now
        try:
            if self.mode == 'sample':
                samples.collect(conn, self.row, self.rank, self.scope, segment, end)
            else:
                self._vm(conn, end)
        finally:
            with self.lock:
                now = time.monotonic()
                self.exposure += now - self.started
                self.started = None
                self.next = now + self.cooldown
        conn.send(b'off')

    def _vm(self, conn, end):
        try:
            self.tracer.enable_tracer()
            remaining(end)
            conn.send(b'ready')
            conn.settimeout(max(0., end - time.monotonic()))
            conn.recv(1)  # Early release, client death, or local monotonic expiry.
        finally:
            try:
                self.tracer.disable_tracer()
            except Exception:
                logging.exception('VM tracer cleanup failed, disabling new leases')
                self.stop.set()
                raise


def remaining(end):
    seconds = end - time.monotonic()
    if seconds <= 0:
        raise TimeoutError('trace lease expired')
    return seconds


@contextmanager
def _one(directory, scope, segment, end, rank, mode):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
        conn.settimeout(remaining(end))
        conn.connect(endpoint(directory, rank))
        conn.send(json.dumps([scope, rank, segment, end, mode]).encode())
        if conn.recv(10) != b'ready':
            raise ConnectionError('rank declined')
        try:
            yield
        finally:
            conn.settimeout(remaining(end))
            if mode == 'vm':
                conn.send(b'x')
            if conn.recv(10) != b'off':
                raise ConnectionError('missing stop acknowledgement')


@contextmanager
def open_pair(directory, scope, segment, end, mode='vm'):
    with ExitStack() as group:
        for rank in (0,1):
            group.enter_context(_one(directory, scope, segment, end, rank, mode))
        yield
