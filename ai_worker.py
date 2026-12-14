"""
Background Asynchronous AI Inpainting Queue (PyQt5 + daemon worker thread).
Keeps the optical canvas 100% responsive during LaMa ONNX CPU/GPU inference
and prevents race conditions via monotonic generation tokens.
"""
import queue
import threading
from PyQt5.QtCore import QObject, pyqtSignal

from stitch_core import apply_eraser_strokes_on_bgr


class AsyncInpaintWorker(QObject):
    """
    Single-threaded sequential background runner for AI eraser strokes.
    Emits:
      job_done(generation, stroke_uid, result_bgr)
      job_failed(generation, stroke_uid, error_msg)
      busy_changed(is_busy)
    """
    job_done = pyqtSignal(int, int, object)
    job_failed = pyqtSignal(int, int, str)
    busy_changed = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._q = queue.Queue()
        self._lock = threading.Lock()
        self._active_gen = 0
        self._in_flight = False
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, name="AsyncInpaintWorker", daemon=True)
        self._thread.start()

    def set_generation(self, gen):
        with self._lock:
            self._active_gen = int(gen)

    def is_busy(self):
        with self._lock:
            return self._in_flight or not self._q.empty()

    def submit(self, generation, stroke_uid, base_bgr, strokes, full_size):
        """Submit a snapshot copy of base_bgr and strokes to run asynchronously."""
        with self._lock:
            if self._stopped:
                return
            self._active_gen = int(generation)
        self._q.put((int(generation), int(stroke_uid), base_bgr.copy(), list(strokes), tuple(full_size)))

    def shutdown(self):
        with self._lock:
            self._stopped = True
            self._active_gen += 1
        self._q.put(None)

    def _safe_emit(self, sig, *args):
        try:
            sig.emit(*args)
        except RuntimeError:
            pass

    def _loop(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            gen, uid, base_bgr, strokes, full_size = item
            with self._lock:
                if self._stopped or gen != self._active_gen:
                    idle = self._q.empty()
                    if idle:
                        self._safe_emit(self.busy_changed, False)
                    continue
                self._in_flight = True
            self._safe_emit(self.busy_changed, True)

            try:
                res_bgr = apply_eraser_strokes_on_bgr(base_bgr, strokes, full_size=full_size)
                with self._lock:
                    stale = self._stopped or (gen != self._active_gen)
                if not stale:
                    self._safe_emit(self.job_done, gen, uid, res_bgr)
            except Exception as e:
                with self._lock:
                    stale = self._stopped or (gen != self._active_gen)
                if not stale:
                    self._safe_emit(self.job_failed, gen, uid, str(e))
            finally:
                with self._lock:
                    self._in_flight = False
                    idle = self._q.empty()
                if idle:
                    self._safe_emit(self.busy_changed, False)
