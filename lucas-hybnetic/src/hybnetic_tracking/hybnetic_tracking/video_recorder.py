"""Bounded asynchronous video writer; encoder failures never stop acquisition."""
from pathlib import Path
import queue
import subprocess
import threading
import time


class VideoRecorder:
    def __init__(self, filename, width, height, fps):
        self.filename = Path(filename)
        self.temporary = self.filename.with_name(self.filename.stem + '_tmp.mp4')
        self.logfile = self.filename.with_suffix('.log')
        self.fps = fps
        self.frames = 0
        self.dropped = 0
        self.error = None
        self._queue = queue.Queue(maxsize=3)
        self._stop = threading.Event()
        self._process = None
        self._started = time.monotonic()
        self._ended = None
        self._width, self._height = width, height
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def active(self):
        return not self._stop.is_set() and self.error is None

    @property
    def finished(self):
        return not self._thread.is_alive()

    def submit(self, frame):
        if not self.active:
            return
        try:
            self._queue.put_nowait(frame.copy())
        except queue.Full:
            self.dropped += 1

    def stop(self):
        """Request finalization without blocking the ROS/camera callback."""
        if not self._stop.is_set():
            self._ended = time.monotonic()
            self._stop.set()

    def close(self):
        """Bounded shutdown; terminate an encoder which will not finish."""
        self.stop()
        self._thread.join(timeout=3)
        if self._thread.is_alive() and self._process is not None:
            self._process.kill()
            self._thread.join(timeout=2)

    def _run(self):
        try:
            self.filename.parent.mkdir(parents=True, exist_ok=True)
            with self.logfile.open('w') as log:
                command = [
                    'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
                    '-s', f'{self._width}x{self._height}', '-pix_fmt', 'bgr24',
                    '-r', str(self.fps), '-i', 'pipe:0',
                    '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                    '-vcodec', 'libx264', '-threads', '2', '-preset', 'ultrafast',
                    '-crf', '18', '-pix_fmt', 'yuv420p', str(self.temporary)]
                self._process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                                 stdout=subprocess.DEVNULL, stderr=log)
                while not self._stop.is_set() or not self._queue.empty():
                    try:
                        frame = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        if self._process.poll() is not None:
                            raise RuntimeError(f'FFmpeg exited with code {self._process.returncode}')
                        continue
                    self._process.stdin.write(frame.tobytes())
                    self.frames += 1
                self._process.stdin.close()
                if self._process.wait(timeout=10) != 0:
                    raise RuntimeError('FFmpeg encoding failed')
                elapsed = (self._ended or time.monotonic()) - self._started
                if self.frames:
                    # Preserve overall experiment duration, as the original recorder did.
                    result = subprocess.run([
                        'ffmpeg', '-y', '-itsscale', str(elapsed * self.fps / self.frames),
                        '-i', str(self.temporary), '-c', 'copy', str(self.filename)],
                        stdout=subprocess.DEVNULL, stderr=log, timeout=15)
                    if result.returncode != 0:
                        raise RuntimeError('Video finalization failed; temporary video retained')
                    self.temporary.unlink(missing_ok=True)
                else:
                    raise RuntimeError('No frames recorded')
        except Exception as exc:
            self.error = f'{exc}; details: {self.logfile}'
        finally:
            if self._process is not None:
                if self._process.poll() is None:
                    self._process.kill()
                    self._process.wait()
                if self._process.stdin is not None:
                    try:
                        self._process.stdin.close()
                    except OSError:
                        pass
