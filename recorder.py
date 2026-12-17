"""AuraCam - records the filtered video (+ microphone audio) to an .mp4 file."""
import datetime
import os
import shutil
import subprocess
import threading
import time
import wave

import cv2

NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def out_dir():
    for base in (os.path.join(os.path.expanduser("~"), "Videos", "AuraCam"),
                 os.path.join(os.path.expanduser("~"), "AuraCam_Videos"),
                 os.path.abspath("AuraCam_Videos")):
        try:
            os.makedirs(base, exist_ok=True)
            return base
        except Exception:
            continue
    return os.getcwd()


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def list_mics():
    """[(device_index, name)] of input devices of the default host API (no duplicates)."""
    try:
        import sounddevice as sd
        host = sd.query_devices(kind="input")["hostapi"]
        res, seen = [], set()
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0 and d["hostapi"] == host and d["name"] not in seen:
                seen.add(d["name"])
                res.append((i, d["name"]))
        return res
    except Exception:
        return []


class Recorder:
    def __init__(self, W, H, fps=30, mic=None):
        self.W, self.H, self.fps = W, H, fps
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        d = out_dir()
        self.final = os.path.join(d, "AuraCam_%s.mp4" % stamp)
        self.tmpv = os.path.join(d, "_tmp_%s_v.mp4" % stamp)
        self.wav = os.path.join(d, "_tmp_%s_a.wav" % stamp)
        self.note = ""
        self.n = 0
        self.t0 = time.perf_counter()
        self.proc = self.vw = self.stream = self.wf = None
        self.lock = threading.Lock()
        self.ff = ffmpeg_exe()
        if self.ff:
            cmd = [self.ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", "%dx%d" % (W, H), "-r", str(fps), "-i", "-", "-an",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", self.tmpv]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                             stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
            except Exception:
                self.proc = None
        if self.proc is None:
            self.vw = cv2.VideoWriter(self.final, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            self.note = "ffmpeg not available: saved video without audio mixing. "
        if mic is not None:
            self._start_audio(mic)

    def _start_audio(self, idx):
        try:
            import sounddevice as sd
            sr = int(sd.query_devices(idx)["default_samplerate"])
            self.wf = wave.open(self.wav, "wb")
            self.wf.setnchannels(1)
            self.wf.setsampwidth(2)
            self.wf.setframerate(sr)

            def cb(indata, frames, tm, status):
                with self.lock:
                    if self.wf is not None:
                        self.wf.writeframes(indata.tobytes())

            self.stream = sd.InputStream(device=idx, channels=1, samplerate=sr, dtype="int16", callback=cb)
            self.stream.start()
        except Exception as e:
            self.note += "Microphone failed (%s). " % e
            self.stream = None
            if self.wf is not None:
                self.wf.close()
                self.wf = None

    def write(self, frame):
        """frame: HxWx3 uint8 BGR. Duplicates/drops so video length == real time."""
        due = int((time.perf_counter() - self.t0) * self.fps) + 1 - self.n
        due = min(max(due, 0), 12)
        if due == 0:
            return
        data = frame.tobytes() if self.proc is not None else None
        for _ in range(due):
            try:
                if self.proc is not None:
                    self.proc.stdin.write(data)
                else:
                    self.vw.write(frame)
                self.n += 1
            except Exception:
                self.note += "Video write failed. "
                return

    def stop(self):
        """Finish files. Returns (path, note)."""
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        with self.lock:
            if self.wf is not None:
                self.wf.close()
                self.wf = None
        has_audio = os.path.exists(self.wav) and os.path.getsize(self.wav) > 1000
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=60)
            except Exception:
                pass
            if not os.path.exists(self.tmpv) or self.n == 0:
                self.note += "No video was recorded. "
                self._cleanup()
                return self.final, self.note
            if has_audio:
                cmd = [self.ff, "-y", "-loglevel", "error", "-i", self.tmpv, "-i", self.wav,
                       "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", self.final]
                try:
                    subprocess.run(cmd, timeout=180, creationflags=NO_WINDOW)
                except Exception as e:
                    self.note += "Mixing audio failed (%s). " % e
                if not os.path.exists(self.final):
                    shutil.move(self.tmpv, self.final)
            else:
                shutil.move(self.tmpv, self.final)
                if self.stream is None and not self.note:
                    self.note = "(no microphone selected - video only)"
        else:
            if self.vw is not None:
                self.vw.release()
            if has_audio:
                keep = self.final[:-4] + ".wav"
                shutil.move(self.wav, keep)
                self.note += "Audio saved separately: %s. " % os.path.basename(keep)
        self._cleanup()
        return self.final, self.note.strip()

    def _cleanup(self):
        for p in (self.tmpv, self.wav):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except Exception:
                pass
