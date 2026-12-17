"""AuraCam - live AR filter camera for Windows.
Phone camera (DroidCam / IP Webcam / any MJPEG) -> face + body tracking -> filters
-> live preview, video+audio recording, optional OBS virtual camera."""
import datetime
import os
import queue
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np

import filters as F
from track import build_track
from recorder import Recorder, list_mics, out_dir

APP = "AuraCam"
LOG = os.path.join(os.path.expanduser("~"), "AuraCam_log.txt")
QUALITY = {
    "Fast  - 640x360": ((640, 360), (640, 360)),
    "Balanced  - 854x480": ((854, 480), (854, 480)),
    "Sharp  - 1280x720 (effects 854x480)": ((1280, 720), (854, 480)),
    "Full HD  - 1920x1080 (effects 960x540)": ((1920, 1080), (960, 540)),
}
BG_MODES = {"Auto (like the reference)": "auto", "Keep my room (dim)": "keep", "Black": "black", "White": "white"}


def log(msg):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write("[%s] %s\n" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), msg))
    except Exception:
        pass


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


class Grabber(threading.Thread):
    """Reads the camera non-stop in its own thread (so a slow filter never makes the phone drop
    the stream), keeps only the newest frame, and reconnects automatically."""

    def __init__(self, cfg, put):
        super().__init__(daemon=True)
        self.cfg, self.put = cfg, put
        self.lock = threading.Lock()
        self.frame, self.seq = None, 0
        self.stop_evt = threading.Event()

    def sources(self):
        c = self.cfg
        if c["mode"] == "index":
            return [c["index"]]
        base = c["url"].rstrip("/")
        if base.count("/") > 2:  # user typed a full URL with a path
            return [base]
        return [base + "/video", base + "/mjpegfeed", base + "/videofeed"]

    def _open_one(self, src):
        if isinstance(src, int):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            try:
                cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000,
                                                              cv2.CAP_PROP_READ_TIMEOUT_MSEC, 6000])
            except Exception:
                cap = cv2.VideoCapture(src)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _store(self, fr):
        with self.lock:
            self.frame = fr
            self.seq += 1

    def latest(self):
        with self.lock:
            return self.frame, self.seq

    def run(self):
        wait, tries = 1.0, 0
        while not self.stop_evt.is_set():
            cap = None
            for src in self.sources():
                if self.stop_evt.is_set():
                    break
                self.put("conn", "Connecting ... %s" % ("camera %d" % src if isinstance(src, int) else src))
                try:
                    c = self._open_one(src)
                    ok, fr = c.read() if c.isOpened() else (False, None)
                except Exception:
                    log(traceback.format_exc())
                    c, ok, fr = None, False, None
                if ok and fr is not None:
                    cap = c
                    self._store(fr)
                    break
                if c is not None:
                    c.release()
            if cap is None:
                tries += 1
                self.put("conn", "Cannot connect (try %d). Is the phone app open? Same Wi-Fi? IP / port right? "
                                 "Is another app (DroidCam Client, browser tab) using the camera? Retrying ..." % tries)
                self.stop_evt.wait(wait)
                wait = min(wait * 1.5, 5.0)
                continue
            wait, tries, fails = 1.0, 0, 0
            self.put("conn", "Camera connected")
            while not self.stop_evt.is_set():
                try:
                    ok, fr = cap.read()
                except Exception:
                    ok, fr = False, None
                if ok and fr is not None:
                    fails = 0
                    self._store(fr)
                else:
                    fails += 1
                    if fails > 25:
                        break
                    time.sleep(0.02)
            cap.release()
            if not self.stop_evt.is_set():
                self.put("conn", "Connection lost - reconnecting ...")


class Engine(threading.Thread):
    def __init__(self, cfg, opt, evq, frq):
        super().__init__(daemon=True)
        self.cfg, self.opt, self.evq, self.frq = cfg, opt, evq, frq
        self.stop_evt = threading.Event()

    def put(self, kind, val=None):
        try:
            self.evq.put_nowait((kind, val))
        except queue.Full:
            pass

    def put_frame(self, fr):
        try:
            self.frq.put_nowait(fr)
        except queue.Full:
            pass

    # --- overridable pieces (the self-test replaces them) ---
    def make_grabber(self):
        return Grabber(self.cfg, self.put)

    def make_tracker(self, w, h):
        from tracker import Tracker
        return Tracker(w, h)

    def open_vcam(self, W, H, fps):
        import pyvirtualcam
        return pyvirtualcam.Camera(W, H, fps, fmt=pyvirtualcam.PixelFormat.BGR)

    # --- main loop ---
    def run(self):
        try:
            self._run()
        except Exception as e:
            log(traceback.format_exc())
            self.put("error", "%s\n\n(details saved in %s)" % (e, LOG))
        finally:
            self.put("stopped")

    def _finish_rec(self, rec):
        try:
            self.put("saved", rec.stop())
        except Exception as e:
            log(traceback.format_exc())
            self.put("warn", "Saving the recording failed: %s" % e)

    def _run(self):
        cfg, opt = self.cfg, self.opt
        W, H = cfg["out"]
        fw, fh = cfg["fx"]
        fps = cfg["fps"]
        grab = self.make_grabber()
        grab.start()
        rec = vcam = None
        virt_tried = False
        try:
            self.put("stats", "Loading AI (first start can take ~10 s) ...")
            trk = self.make_tracker(fw, fh)
            blank = np.zeros((fh, fw), np.float32)
            cache, warned = {}, set()
            last_seq = -1
            t0 = last_new = last_fps = time.perf_counter()
            n = nf = 0
            rec_t0 = 0.0
            while not self.stop_evt.is_set():
                raw, seq = grab.latest()
                now = time.perf_counter()
                if raw is None or seq == last_seq:
                    if now - last_new > 2.0 and now - last_fps >= 1.0:
                        last_fps = now
                        self.put("stats", "Waiting for video from the camera ...")
                    time.sleep(0.004)
                    continue
                last_seq, last_new = seq, now

                fr = fit(raw, fw, fh)
                if opt.mirror:
                    fr = cv2.flip(fr, 1)
                try:
                    T = trk.process(fr)
                except Exception as e:
                    if "tracker" not in warned:
                        warned.add("tracker")
                        log(traceback.format_exc())
                        self.put("warn", "Face tracking error (%s: %s). Details: %s" % (type(e).__name__, e, LOG))
                    T = build_track(fw, fh, blank, None)
                f32 = fr.astype(np.float32) * (1.0 / 255.0)
                idx = opt.filter
                flt = cache.get(idx)
                if flt is None:
                    flt = cache[idx] = F.ALL[idx](fw, fh)
                failed = idx in warned
                try:
                    out = flt.apply(f32, T, now - t0, opt)
                except Exception as e:
                    out, failed = f32, True
                    if idx not in warned:
                        warned.add(idx)
                        log("Filter %s\n%s" % (flt.title, traceback.format_exc()))
                        self.put("warn", "Filter '%s' failed (%s: %s) - showing the original. Details: %s"
                                 % (flt.title, type(e).__name__, e, LOG))
                o8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
                if (fw, fh) != (W, H):
                    o8 = cv2.resize(o8, (W, H), interpolation=cv2.INTER_LINEAR)
                o8 = np.ascontiguousarray(o8)

                # optional virtual camera (needs OBS Studio) - never required
                if opt.virt and vcam is None and not virt_tried:
                    virt_tried = True
                    try:
                        vcam = self.open_vcam(W, H, fps)
                        self.put("info", "Virtual camera is ON: pick 'OBS Virtual Camera' in other apps.")
                    except Exception as e:
                        log("Virtual camera: %s" % traceback.format_exc())
                        self.put("virt_off", "Virtual camera is OFF (it needs OBS Studio installed). "
                                             "Preview and recording work without it.")
                if not opt.virt:
                    virt_tried = False
                    if vcam is not None:
                        vcam.close()
                        vcam = None
                if vcam is not None:
                    vcam.send(o8)

                # recording (video + microphone)
                if opt.record and rec is None:
                    rec, rec_t0 = Recorder(W, H, fps, opt.mic), now
                    self.put("info", "Recording started.")
                elif not opt.record and rec is not None:
                    self._finish_rec(rec)
                    rec = None
                if rec is not None:
                    rec.write(o8)

                n += 1
                nf += 1
                if opt.preview and n % 2 == 0:
                    pw = 430 if opt.compare else 600
                    ph = int(pw * H / W)
                    small = cv2.resize(o8, (pw, ph), interpolation=cv2.INTER_AREA)
                    cv2.rectangle(small, (0, 0), (pw, 22), (0, 0, 0), -1)
                    label = flt.title + ("   [FILTER ERROR - original shown]" if failed else "")
                    cv2.putText(small, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (60, 60, 255) if failed else (255, 255, 0), 1, cv2.LINE_AA)
                    if opt.compare:
                        orig = cv2.resize(fr, (pw, ph), interpolation=cv2.INTER_AREA)
                        cv2.rectangle(orig, (0, 0), (pw, 22), (0, 0, 0), -1)
                        cv2.putText(orig, "ORIGINAL", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                        small = np.hstack([orig, small])
                    self.put_frame(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                if now - last_fps >= 1.0:
                    txt = "%.0f fps" % (nf / (now - last_fps))
                    if rec is not None:
                        s = int(now - rec_t0)
                        txt += "     REC %02d:%02d" % (s // 60, s % 60)
                    self.put("stats", txt)
                    last_fps, nf = now, 0
        finally:
            grab.stop_evt.set()
            if rec is not None:
                self._finish_rec(rec)
            if vcam is not None:
                try:
                    vcam.close()
                except Exception:
                    pass


class App:
    def __init__(self, root):
        self.root = root
        root.title("AuraCam - Live Filter Camera")
        root.geometry("1120x730")
        root.minsize(980, 640)
        root.configure(bg="#0e0e14")
        self.opt = F.Opt()
        self.evq = queue.Queue(maxsize=200)
        self.frq = queue.Queue(maxsize=2)
        self.engine = None
        self.photo = None
        self.mic_map = {}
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
        for name in ("TLabel", "TFrame", "TCheckbutton", "TRadiobutton"):
            st.configure(name, background=bg, foreground=fg)
        st.configure("TLabelframe", background=bg)
        st.configure("TLabelframe.Label", background=bg, foreground="#9aa0ff")
        st.configure("Go.TButton", font=("Segoe UI", 11, "bold"), padding=8)

    def _build(self):
        left = ttk.Frame(self.root)
        left.pack(side="left", fill="y", padx=10, pady=10)
        right = ttk.Frame(self.root)
        right.pack(side="right", fill="both", expand=True, padx=(0, 10), pady=10)

        # 1. camera source
        box = ttk.LabelFrame(left, text=" 1. Camera source ")
        box.pack(fill="x", pady=3)
        self.mode = tk.StringVar(value="url")
        ttk.Radiobutton(box, text="Phone over Wi-Fi (IP)", variable=self.mode, value="url").grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=2)
        self.ip = tk.StringVar(value="192.168.0.100")
        self.port = tk.StringVar(value="4747")
        ttk.Entry(box, textvariable=self.ip, width=16).grid(row=1, column=0, padx=6, pady=2, sticky="w")
        ttk.Label(box, text=":").grid(row=1, column=1)
        ttk.Entry(box, textvariable=self.port, width=6).grid(row=1, column=2, padx=6, sticky="w")
        ttk.Label(box, text="DroidCam port 4747  |  IP Webcam app port 8080", foreground="#8890b0").grid(row=2, column=0, columnspan=3, sticky="w", padx=6)
        ttk.Radiobutton(box, text="Webcam / DroidCam Client (number)", variable=self.mode, value="index").grid(row=3, column=0, columnspan=3, sticky="w", padx=6, pady=2)
        self.cam = tk.StringVar(value="0")
        self.cam_combo = ttk.Combobox(box, textvariable=self.cam, values=[str(i) for i in range(6)], width=14)
        self.cam_combo.grid(row=4, column=0, padx=6, pady=(0, 6), sticky="w")
        self.scan_btn = ttk.Button(box, text="Scan", width=6, command=self.scan)
        self.scan_btn.grid(row=4, column=2, padx=6, pady=(0, 6))

        # 2. quality
        box = ttk.LabelFrame(left, text=" 2. Quality ")
        box.pack(fill="x", pady=3)
        self.quality = tk.StringVar(value=list(QUALITY)[1])
        self.q_combo = ttk.Combobox(box, textvariable=self.quality, values=list(QUALITY), state="readonly", width=38)
        self.q_combo.pack(padx=6, pady=5)

        # 3. filters
        box = ttk.LabelFrame(left, text=" 3. Filter (change anytime) ")
        box.pack(fill="x", pady=3)
        fr = ttk.Frame(box)
        fr.pack(fill="x", padx=6, pady=5)
        self.lb = tk.Listbox(fr, height=8, bg="#1c1c28", fg="#e8e8f0", selectbackground="#6a5cff", activestyle="none",
                             exportselection=False, relief="flat", font=("Segoe UI", 10))
        sb = ttk.Scrollbar(fr, orient="vertical", command=self.lb.yview)
        self.lb.config(yscrollcommand=sb.set)
        for c in F.ALL:
            self.lb.insert("end", c.title)
        self.lb.pack(side="left", fill="x", expand=True)
        sb.pack(side="right", fill="y")
        self.lb.bind("<<ListboxSelect>>", self.on_pick)

        # 4. tweaks
        box = ttk.LabelFrame(left, text=" 4. Tweaks ")
        box.pack(fill="x", pady=3)
        ttk.Label(box, text="Effect strength").grid(row=0, column=0, sticky="w", padx=6)
        self.inten = tk.DoubleVar(value=1.0)
        ttk.Scale(box, from_=0.3, to=1.6, variable=self.inten, length=170,
                  command=lambda v: setattr(self.opt, "intensity", float(v))).grid(row=0, column=1, padx=6, pady=2)
        ttk.Label(box, text="Hide my face (0-1)").grid(row=1, column=0, sticky="w", padx=6)
        self.hide = tk.DoubleVar(value=1.0)
        ttk.Scale(box, from_=0.0, to=1.0, variable=self.hide, length=170,
                  command=lambda v: setattr(self.opt, "hide", float(v))).grid(row=1, column=1, padx=6, pady=2)
        ttk.Label(box, text="Background").grid(row=2, column=0, sticky="w", padx=6)
        self.bgv = tk.StringVar(value=list(BG_MODES)[0])
        bgc = ttk.Combobox(box, textvariable=self.bgv, values=list(BG_MODES), state="readonly", width=22)
        bgc.grid(row=2, column=1, padx=6, pady=2)
        bgc.bind("<<ComboboxSelected>>", lambda e: setattr(self.opt, "bg", BG_MODES[self.bgv.get()]))
        self.mir = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Mirror image", variable=self.mir,
                        command=lambda: setattr(self.opt, "mirror", self.mir.get())).grid(row=3, column=0, sticky="w", padx=6)
        self.cmp = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Compare (original | filter)", variable=self.cmp,
                        command=lambda: setattr(self.opt, "compare", self.cmp.get())).grid(row=3, column=1, sticky="w", padx=6)
        self.virt = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Also send to virtual camera (needs OBS Studio)", variable=self.virt,
                        command=lambda: setattr(self.opt, "virt", self.virt.get())).grid(row=4, column=0, columnspan=2, sticky="w", padx=6, pady=(0, 4))

        self.btn = ttk.Button(left, text="START CAMERA", style="Go.TButton", command=self.toggle)
        self.btn.pack(fill="x", pady=(8, 2))

        # right side: preview + recording
        self.view = tk.Label(right, bg="#000000", text="Preview appears here after START", fg="#666677")
        self.view.pack(fill="both", expand=True)
        bar = ttk.Frame(right)
        bar.pack(fill="x", pady=(6, 0))
        self.rec_btn = ttk.Button(bar, text="REC (record video + audio)", command=self.toggle_rec)
        self.rec_btn.pack(side="left")
        ttk.Label(bar, text="  Mic:").pack(side="left")
        mics = list_mics()
        self.mic_map = {"No microphone (video only)": None}
        for idx, name in mics:
            self.mic_map[name[:48]] = idx
        self.micv = tk.StringVar(value=(list(self.mic_map)[1] if mics else list(self.mic_map)[0]))
        mc = ttk.Combobox(bar, textvariable=self.micv, values=list(self.mic_map), state="readonly", width=34)
        mc.pack(side="left", padx=4)
        mc.bind("<<ComboboxSelected>>", lambda e: self.set_mic())
        self.set_mic()
        ttk.Button(bar, text="Open videos folder", command=self.open_folder).pack(side="right")
        self.stats = tk.StringVar(value="")
        self.conn = tk.StringVar(value="Ready. Open the camera app on your phone, then press START CAMERA.")
        self.warn = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.stats, font=("Segoe UI", 10, "bold")).pack(fill="x", pady=(6, 0))
        ttk.Label(right, textvariable=self.conn, wraplength=700, justify="left").pack(fill="x")
        ttk.Label(right, textvariable=self.warn, wraplength=700, justify="left", foreground="#ff6b6b").pack(fill="x")

    # ---- actions ----
    def set_mic(self):
        self.opt.mic = self.mic_map.get(self.micv.get())

    def on_pick(self, _e=None):
        sel = self.lb.curselection()
        if sel:
            self.select_filter(sel[0])

    def select_filter(self, i):
        self.opt.filter = i
        self.opt.hide = F.ALL[i].hide
        self.hide.set(F.ALL[i].hide)
        self.lb.selection_clear(0, "end")
        self.lb.selection_set(i)
        self.warn.set("")

    def open_folder(self):
        try:
            os.startfile(out_dir())
        except Exception:
            self.conn.set("Videos are saved in: %s" % out_dir())

    def scan(self):
        self.conn.set("Scanning cameras ...")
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
        self.conn.set("Found: %s" % (", ".join(found) if found else "nothing - is the camera busy in another app?"))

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
                if not ip:
                    raise ValueError
                url = ip if ip.startswith("http") else "http://%s:%s" % (ip, self.port.get().strip())
                cfg = {"mode": "url", "url": url}
        except ValueError:
            messagebox.showerror(APP, "Camera number / IP is not valid.")
            return
        out, fx = QUALITY[self.quality.get()]
        cfg.update({"out": out, "fx": fx, "fps": 30})
        self.opt.record = False
        self.rec_btn.config(text="REC (record video + audio)")
        self.warn.set("")
        self.engine = Engine(cfg, self.opt, self.evq, self.frq)
        self.engine.start()
        self.btn.config(text="STOP CAMERA")
        for w in (self.scan_btn, self.q_combo):
            w.config(state="disabled")

    def toggle_rec(self):
        if not (self.engine and self.engine.is_alive()):
            messagebox.showinfo(APP, "Press START CAMERA first, then REC.")
            return
        self.set_mic()
        self.opt.record = not self.opt.record
        self.rec_btn.config(text="STOP REC" if self.opt.record else "REC (record video + audio)")
        if not self.opt.record:
            self.conn.set("Saving the video ...")

    def poll(self):
        try:
            while True:
                kind, val = self.evq.get_nowait()
                if kind in ("conn", "info"):
                    self.conn.set(val)
                elif kind == "stats":
                    self.stats.set(val)
                elif kind == "warn":
                    self.warn.set(val)
                elif kind == "virt_off":
                    self.virt.set(False)
                    self.opt.virt = False
                    self.warn.set(val)
                elif kind == "saved":
                    path, note = val
                    self.conn.set("Saved: %s  %s" % (path, note))
                    self.opt.record = False
                    self.rec_btn.config(text="REC (record video + audio)")
                elif kind == "error":
                    messagebox.showerror(APP, val)
                elif kind == "stopped":
                    self.btn.config(text="START CAMERA", state="normal")
                    self.scan_btn.config(state="normal")
                    self.q_combo.config(state="readonly")
                    self.opt.record = False
                    self.rec_btn.config(text="REC (record video + audio)")
                    self.stats.set("")
        except queue.Empty:
            pass
        last = None
        try:
            while True:
                last = self.frq.get_nowait()
        except queue.Empty:
            pass
        if last is not None:
            try:
                from PIL import Image, ImageTk
                vw, vh = max(200, self.view.winfo_width()), max(150, self.view.winfo_height())
                h, w = last.shape[:2]
                sc = min(vw / w, vh / h)
                img = Image.fromarray(last).resize((max(1, int(w * sc)), max(1, int(h * sc))))
                self.photo = ImageTk.PhotoImage(img)
                self.view.config(image=self.photo, text="")
            except Exception:
                log(traceback.format_exc())
        self.root.after(30, self.poll)

    def on_close(self):
        if self.engine and self.engine.is_alive():
            self.opt.record = False
            self.engine.stop_evt.set()
            self.engine.join(timeout=8.0)
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        messagebox.showerror(APP, traceback.format_exc())
