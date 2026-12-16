"""AuraCam - live AR filter camera for Windows.
Phone camera (DroidCam) -> face/body tracking -> filters -> OBS Virtual Camera."""
import os
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np

import filters as F

APP = "AuraCam"
QUALITY = {
    "Fast  - 640x360": ((640, 360), (640, 360)),
    "Balanced  - 854x480": ((854, 480), (854, 480)),
    "Sharp  - 1280x720 (effects 854x480)": ((1280, 720), (854, 480)),
    "Full HD  - 1920x1080 (effects 960x540)": ((1920, 1080), (960, 540)),
}
BG_MODES = {"Auto (like the reference)": "auto", "Keep my room (dim)": "keep", "Black": "black", "White": "white"}


def fit(frame, W, H):
    """center-crop to aspect, resize to W x H"""
    h, w = frame.shape[:2]
    ar = W / H
    if w / h > ar:
        nw = int(h * ar)
        x0 = (w - nw) // 2
        frame = frame[:, x0:x0 + nw]
    else:
        nh = int(w / ar)
        y0 = (h - nh) // 2
        frame = frame[y0:y0 + nh]
    interp = cv2.INTER_AREA if frame.shape[1] > W else cv2.INTER_LINEAR
    return cv2.resize(frame, (W, H), interpolation=interp)


class Engine(threading.Thread):
    def __init__(self, cfg, opt, outq):
        super().__init__(daemon=True)
        self.cfg, self.opt, self.q = cfg, opt, outq
        self.stop_evt = threading.Event()

    def put(self, kind, val=None):
        try:
            self.q.put_nowait((kind, val))
        except queue.Full:
            pass

    # --- overridable pieces (also used by the self-test) ---
    def open_capture(self):
        c = self.cfg
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")
        if c["mode"] == "index":
            cap = cv2.VideoCapture(c["index"], cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            cap = cv2.VideoCapture(c["url"])
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if not cap.isOpened():
            raise RuntimeError("Could not open the camera / ক্যামেরা খোলা যায়নি.\n"
                               "Check the camera number, or the phone IP + DroidCam app is running.")
        return cap

    def open_camera(self, W, H, fps):
        import pyvirtualcam
        try:
            return pyvirtualcam.Camera(W, H, fps, fmt=pyvirtualcam.PixelFormat.BGR)
        except Exception as e:
            raise RuntimeError(
                "Virtual camera could not start / ভার্চুয়াল ক্যামেরা চালু হয়নি.\n"
                "1) Install OBS Studio  2) open OBS once, click 'Start Virtual Camera', then 'Stop' and close OBS.\n"
                "(OBS's own virtual camera must NOT be running while AuraCam runs.)\n\nDetails: %s" % e)

    def make_tracker(self, w, h):
        from tracker import Tracker
        return Tracker(w, h)

    # --- main loop ---
    def run(self):
        try:
            self._run()
        except Exception as e:
            traceback.print_exc()
            self.put("error", str(e))
        finally:
            self.put("stopped")

    def _run(self):
        cfg, opt = self.cfg, self.opt
        W, H = cfg["out"]
        fw, fh = cfg["fx"]
        self.put("status", "Opening camera ...")
        cap = self.open_capture()
        try:
            self.put("status", "Loading AI (first start can take ~10 s) ...")
            trk = self.make_tracker(fw, fh)
            cam = self.open_camera(W, H, cfg["fps"])
            self.put("status", "Running. In Zoom / Meet / OBS choose camera: 'OBS Virtual Camera'")
            cache, warned = {}, set()
            fails, n, t0 = 0, 0, time.perf_counter()
            tf, nf = t0, 0
            while not self.stop_evt.is_set():
                ok, raw = cap.read()
                if not ok or raw is None:
                    fails += 1
                    if fails > 90:
                        raise RuntimeError("No video coming from the camera / ক্যামেরা থেকে ভিডিও আসছে না.")
                    time.sleep(0.03)
                    continue
                fails = 0
                fr = fit(raw, fw, fh)
                if opt.mirror:
                    fr = cv2.flip(fr, 1)
                now = time.perf_counter()
                T = trk.process(fr)
                f32 = fr.astype(np.float32) * (1.0 / 255.0)
                idx = opt.filter
                flt = cache.get(idx)
                if flt is None:
                    flt = cache[idx] = F.ALL[idx](fw, fh)
                try:
                    out = flt.apply(f32, T, now - t0, opt)
                except Exception as e:
                    out = f32
                    if idx not in warned:
                        warned.add(idx)
                        traceback.print_exc()
                        self.put("warn", "%s: %s: %s" % (flt.title, type(e).__name__, e))
                o8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
                if (fw, fh) != (W, H):
                    o8 = cv2.resize(o8, (W, H), interpolation=cv2.INTER_LINEAR)
                cam.send(np.ascontiguousarray(o8))
                n += 1
                nf += 1
                if opt.preview and n % 2 == 0:
                    pw = 520
                    small = cv2.resize(o8, (pw, int(pw * H / W)), interpolation=cv2.INTER_AREA)
                    self.put("frame", cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                t = time.perf_counter()
                if t - tf >= 1.0:
                    self.put("fps", nf / (t - tf))
                    tf, nf = t, 0
                cam.sleep_until_next_frame()
            cam.close()
        finally:
            cap.release()


class App:
    def __init__(self, root):
        self.root = root
        root.title("AuraCam - Live Filter Camera")
        root.geometry("1040x680")
        root.configure(bg="#0e0e14")
        self.opt = F.Opt()
        self.opt.preview = True
        self.q = queue.Queue(maxsize=4)
        self.engine = None
        self.photo = None
        self._style()
        self._build()
        self.select_filter(1)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.poll()

    def _style(self):
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except Exception:
            pass
        bg, fg = "#0e0e14", "#e8e8f0"
        st.configure(".", background=bg, foreground=fg, fieldbackground="#1c1c28")
        st.configure("TLabel", background=bg, foreground=fg)
        st.configure("TFrame", background=bg)
        st.configure("TLabelframe", background=bg, foreground="#9aa0ff")
        st.configure("TLabelframe.Label", background=bg, foreground="#9aa0ff")
        st.configure("TCheckbutton", background=bg, foreground=fg)
        st.configure("TRadiobutton", background=bg, foreground=fg)
        st.configure("Go.TButton", font=("Segoe UI", 11, "bold"), padding=8)
        st.configure("Horizontal.TScale", background=bg)

    def _build(self):
        left = ttk.Frame(self.root)
        left.pack(side="left", fill="y", padx=10, pady=10)
        right = ttk.Frame(self.root)
        right.pack(side="right", fill="both", expand=True, padx=(0, 10), pady=10)

        # camera source
        box = ttk.LabelFrame(left, text=" 1. Camera source ")
        box.pack(fill="x", pady=4)
        self.mode = tk.StringVar(value="url")
        ttk.Radiobutton(box, text="DroidCam over Wi-Fi (phone IP)", variable=self.mode, value="url").grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=2)
        self.ip = tk.StringVar(value="192.168.0.100")
        self.port = tk.StringVar(value="4747")
        ttk.Entry(box, textvariable=self.ip, width=16).grid(row=1, column=0, padx=6, pady=2, sticky="w")
        ttk.Label(box, text=":").grid(row=1, column=1)
        ttk.Entry(box, textvariable=self.port, width=6).grid(row=1, column=2, padx=6, sticky="w")
        ttk.Radiobutton(box, text="Webcam / DroidCam Client (number)", variable=self.mode, value="index").grid(row=2, column=0, columnspan=3, sticky="w", padx=6, pady=2)
        self.cam = tk.StringVar(value="0")
        self.cam_combo = ttk.Combobox(box, textvariable=self.cam, values=[str(i) for i in range(6)], width=14)
        self.cam_combo.grid(row=3, column=0, padx=6, pady=(0, 6), sticky="w")
        self.scan_btn = ttk.Button(box, text="Scan", width=6, command=self.scan)
        self.scan_btn.grid(row=3, column=2, padx=6, pady=(0, 6))

        # quality
        box = ttk.LabelFrame(left, text=" 2. Quality ")
        box.pack(fill="x", pady=4)
        self.quality = tk.StringVar(value=list(QUALITY)[1])
        self.q_combo = ttk.Combobox(box, textvariable=self.quality, values=list(QUALITY), state="readonly", width=38)
        self.q_combo.pack(padx=6, pady=6)

        # filters
        box = ttk.LabelFrame(left, text=" 3. Filter (live - change anytime) ")
        box.pack(fill="x", pady=4)
        self.lb = tk.Listbox(box, height=len(F.ALL), bg="#1c1c28", fg="#e8e8f0", selectbackground="#6a5cff",
                             activestyle="none", exportselection=False, relief="flat", font=("Segoe UI", 10))
        for c in F.ALL:
            self.lb.insert("end", c.title)
        self.lb.pack(fill="x", padx=6, pady=6)
        self.lb.bind("<<ListboxSelect>>", lambda e: self.select_filter(self.lb.curselection()[0]) if self.lb.curselection() else None)

        # sliders
        box = ttk.LabelFrame(left, text=" 4. Tweaks ")
        box.pack(fill="x", pady=4)
        ttk.Label(box, text="Effect strength").grid(row=0, column=0, sticky="w", padx=6)
        self.inten = tk.DoubleVar(value=1.0)
        ttk.Scale(box, from_=0.3, to=1.6, variable=self.inten, length=180,
                  command=lambda v: setattr(self.opt, "intensity", float(v))).grid(row=0, column=1, padx=6, pady=3)
        ttk.Label(box, text="Hide my face (0-1)").grid(row=1, column=0, sticky="w", padx=6)
        self.hide = tk.DoubleVar(value=1.0)
        ttk.Scale(box, from_=0.0, to=1.0, variable=self.hide, length=180,
                  command=lambda v: setattr(self.opt, "hide", float(v))).grid(row=1, column=1, padx=6, pady=3)
        ttk.Label(box, text="Background").grid(row=2, column=0, sticky="w", padx=6)
        self.bgv = tk.StringVar(value=list(BG_MODES)[0])
        bgc = ttk.Combobox(box, textvariable=self.bgv, values=list(BG_MODES), state="readonly", width=22)
        bgc.grid(row=2, column=1, padx=6, pady=3)
        bgc.bind("<<ComboboxSelected>>", lambda e: setattr(self.opt, "bg", BG_MODES[self.bgv.get()]))
        self.mir = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Mirror image", variable=self.mir,
                        command=lambda: setattr(self.opt, "mirror", self.mir.get())).grid(row=3, column=0, sticky="w", padx=6)
        self.prev = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="Show preview", variable=self.prev,
                        command=lambda: setattr(self.opt, "preview", self.prev.get())).grid(row=3, column=1, sticky="w", padx=6)

        self.btn = ttk.Button(left, text="START", style="Go.TButton", command=self.toggle)
        self.btn.pack(fill="x", pady=(8, 2))

        self.view = tk.Label(right, bg="#000000", text="Preview", fg="#555")
        self.view.pack(fill="both", expand=True)
        self.status = tk.StringVar(value="Ready. Open the DroidCam app on your phone, then press START.")
        ttk.Label(right, textvariable=self.status, wraplength=620, justify="left").pack(fill="x", pady=(6, 0))

    # ---- actions ----
    def select_filter(self, i):
        self.opt.filter = i
        self.opt.hide = F.ALL[i].hide
        self.hide.set(F.ALL[i].hide)
        self.lb.selection_clear(0, "end")
        self.lb.selection_set(i)

    def scan(self):
        self.status.set("Scanning cameras ...")
        self.root.update_idletasks()
        found = []
        for i in range(8):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                ok, fr = cap.read()
                if ok:
                    found.append("%d  (%dx%d)" % (i, fr.shape[1], fr.shape[0]))
            cap.release()
        self.cam_combo["values"] = found or ["0"]
        if found:
            self.cam.set(found[0])
        self.status.set("Found: %s" % (", ".join(found) if found else "nothing - is the camera in use by another app?"))

    def toggle(self):
        if self.engine and self.engine.is_alive():
            self.engine.stop_evt.set()
            self.btn.config(state="disabled")
            return
        try:
            if self.mode.get() == "index":
                cfg = {"mode": "index", "index": int(self.cam.get().split()[0])}
            else:
                ip = self.ip.get().strip()
                url = ip if ip.startswith("http") else "http://%s:%s/video" % (ip, self.port.get().strip())
                cfg = {"mode": "url", "url": url}
        except ValueError:
            messagebox.showerror(APP, "Camera number is not valid.")
            return
        out, fx = QUALITY[self.quality.get()]
        cfg.update({"out": out, "fx": fx, "fps": 30})
        self.opt.preview = self.prev.get()
        self.engine = Engine(cfg, self.opt, self.q)
        self.engine.start()
        self.btn.config(text="STOP")
        for w in (self.scan_btn, self.q_combo):
            w.config(state="disabled")

    def poll(self):
        last = None
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "frame":
                    last = val
                elif kind == "status":
                    self.status.set(val)
                elif kind == "fps":
                    self.status.set("Running - %.0f fps. Camera name in other apps: 'OBS Virtual Camera'" % val)
                elif kind == "warn":
                    self.status.set("Filter error (showing original): " + val)
                elif kind == "error":
                    messagebox.showerror(APP, val)
                    self.status.set("Stopped.")
                elif kind == "stopped":
                    self.btn.config(text="START", state="normal")
                    self.scan_btn.config(state="normal")
                    self.q_combo.config(state="readonly")
        except queue.Empty:
            pass
        if last is not None:
            try:
                from PIL import Image, ImageTk
                vw, vh = max(200, self.view.winfo_width()), max(150, self.view.winfo_height())
                h, w = last.shape[:2]
                sc = min(vw / w, vh / h)
                img = Image.fromarray(last).resize((int(w * sc), int(h * sc)))
                self.photo = ImageTk.PhotoImage(img)
                self.view.config(image=self.photo, text="")
            except Exception:
                pass
        self.root.after(30, self.poll)

    def on_close(self):
        if self.engine and self.engine.is_alive():
            self.engine.stop_evt.set()
            self.engine.join(timeout=2.0)
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        messagebox.showerror(APP, traceback.format_exc())
