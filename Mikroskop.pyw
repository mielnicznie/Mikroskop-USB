#!/usr/bin/env python3
"""Mikroskop USB - podgląd i obsługa mikroskopu / kamery USB.

Obrót i odbicia obrazu, zoom cyfrowy z przesuwaniem, korekcja obrazu,
pomiary z kalibracją skali, nakładki, zdjęcia i nagrywanie wideo.
"""
import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import ctypes
import datetime
import json
import math
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QPointF, QRectF, Qt

APP_NAME = "Mikroskop USB"
APP_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = APP_DIR / "ustawienia.json"
LOG_FILE = APP_DIR / "mikroskop.log"
ICON_FILE = APP_DIR / "mikroskop.ico"
FALLBACK_RES = [(1920, 1080), (1600, 1200), (1280, 960), (1280, 720), (800, 600), (640, 480)]
NON_MICROSCOPE_WORDS = ("virtual", "nvidia", "obs", "user facing", "integrated", "facetime",
                        "webcam", "ir camera", "droidcam", "snap camera")

DEFAULT_PARAMS = {
    "rot90": 0, "flip_h": False, "flip_v": False, "angle": 0.0,
    "brightness": 0, "contrast": 1.0, "gamma": 1.0, "saturation": 1.0,
    "sharpen": 0.0, "avg": 1, "clahe": False, "gray": False, "invert": False,
    "wb": [1.0, 1.0, 1.0],  # wzmocnienia kanałów B, G, R
}

ALIGN_CENTER = int(Qt.AlignmentFlag.AlignCenter.value)
WORD_WRAP = int(Qt.TextFlag.TextWordWrap.value)


def log(msg):
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}\n")
    except OSError:
        pass


def stamp():
    return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def unique_path(folder, stem, ext):
    path = Path(folder) / f"{stem}{ext}"
    i = 2
    while path.exists():
        path = Path(folder) / f"{stem}_{i}{ext}"
        i += 1
    return path


def default_save_dir():
    pics = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.PicturesLocation)
    return str(Path(pics or Path.home()) / "Mikroskop")


# --------------------------------------------------------------------------- kamery

def list_cameras():
    """Nazwy kamer w kolejności DirectShow (= indeksy OpenCV z CAP_DSHOW)."""
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(FilterGraph().get_input_devices())
    except Exception as e:
        log(f"pygrabber: {e!r}")
    names = []
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        ok = cap.isOpened()
        cap.release()
        if not ok:
            break
        names.append(f"Kamera {i + 1}")
    return names


def list_resolutions(name):
    res = set()
    try:
        from PySide6.QtMultimedia import QMediaDevices
        for dev in QMediaDevices.videoInputs():
            if dev.description() == name:
                for fmt in dev.videoFormats():
                    r = fmt.resolution()
                    if r.width() > 0 and r.height() > 0:
                        res.add((r.width(), r.height()))
    except Exception as e:
        log(f"QMediaDevices: {e!r}")
    if not res:
        res = set(FALLBACK_RES)
    return sorted(res, key=lambda r: (r[0] * r[1], r[0]), reverse=True)


def guess_default_camera(names):
    for i, n in enumerate(names):
        if not any(w in n.lower() for w in NON_MICROSCOPE_WORDS):
            return i
    return 0


# --------------------------------------------------------------------------- obróbka obrazu

def build_lut(p):
    x = np.arange(256, dtype=np.float32)
    chans = []
    for gain in p["wb"]:
        y = np.clip(x * gain, 0, 255) / 255.0
        y = np.power(y, 1.0 / p["gamma"])
        y = (y - 0.5) * p["contrast"] + 0.5 + p["brightness"] / 200.0
        chans.append(np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8))
    return np.dstack(chans).reshape(1, 256, 3)


def orientation_matrix(w, h, p):
    """Macierz 3x3 (obrót o k*90°, odbicia, obrót o dowolny kąt) i rozmiar obrazu wynikowego."""
    k = p["rot90"] % 4
    m = {0: [[1, 0, 0], [0, 1, 0]],
         1: [[0, -1, h - 1], [1, 0, 0]],
         2: [[-1, 0, w - 1], [0, -1, h - 1]],
         3: [[0, 1, 0], [-1, 0, w - 1]]}[k]
    m = np.array(m + [[0, 0, 1]], dtype=np.float64)
    ow, oh = (h, w) if k % 2 else (w, h)
    if p["flip_h"]:
        m = np.array([[-1, 0, ow - 1], [0, 1, 0], [0, 0, 1]]) @ m
    if p["flip_v"]:
        m = np.array([[1, 0, 0], [0, -1, oh - 1], [0, 0, 1]]) @ m
    rot = cv2.getRotationMatrix2D(((ow - 1) / 2, (oh - 1) / 2), -p["angle"], 1.0)
    m = np.vstack([rot, [0, 0, 1]]) @ m
    return m, (ow, oh)


def process_frame(frame, p, cache):
    img = frame
    if abs(p["angle"]) > 0.01:
        # wszystko w jednej transformacji - szybciej niż rotate + flip + warpAffine
        h, w = img.shape[:2]
        m, size = orientation_matrix(w, h, p)
        img = cv2.warpAffine(img, m[:2], size, flags=cv2.INTER_LINEAR)
    else:
        k = p["rot90"] % 4
        if k:
            img = cv2.rotate(img, (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180,
                                   cv2.ROTATE_90_COUNTERCLOCKWISE)[k])
        if p["flip_h"] or p["flip_v"]:
            img = cv2.flip(img, -1 if (p["flip_h"] and p["flip_v"]) else (1 if p["flip_h"] else 0))

    key = (tuple(p["wb"]), p["gamma"], p["contrast"], p["brightness"])
    if key != ((1.0, 1.0, 1.0), 1.0, 1.0, 0):
        if cache.get("lut_key") != key:
            cache["lut_key"] = key
            cache["lut"] = build_lut(p)
        img = cv2.LUT(img, cache["lut"])

    if p["clahe"]:
        if "clahe" not in cache:
            cache["clahe"] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        y, cr, cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb))
        img = cv2.cvtColor(cv2.merge((cache["clahe"].apply(y), cr, cb)), cv2.COLOR_YCrCb2BGR)

    if p["gray"]:
        img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif abs(p["saturation"] - 1.0) > 0.01:
        s = p["saturation"]
        luma = np.outer(np.ones(3), [0.114, 0.587, 0.299])  # wagi B, G, R
        img = cv2.transform(img, (s * np.eye(3) + (1.0 - s) * luma).astype(np.float32))

    if p["sharpen"] > 0.01:
        blur = cv2.GaussianBlur(img, (0, 0), 1.5)
        img = cv2.addWeighted(img, 1.0 + p["sharpen"], blur, -p["sharpen"], 0)

    if p["invert"]:
        img = cv2.bitwise_not(img)
    return img


def sharpness(frame):
    """Ostrość środkowej części kadru (wariancja laplasjanu)."""
    h, w = frame.shape[:2]
    crop = frame[h // 4: h - h // 4, w // 4: w - w // 4]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def letterbox(img, size):
    W, H = size
    h, w = img.shape[:2]
    s = min(W / w, H / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    out = np.zeros((H, W, 3), np.uint8)
    x, y = (W - nw) // 2, (H - nh) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


class FFmpegWriter:
    """H.264 przez ffmpeg (libx264, CRF) - dobra jakość przy małych plikach.
    Wbudowany koder Windows (MSMF) zapisuje stałe ~60 Mb/s, czyli ~450 MB na minutę."""

    def __init__(self, exe, path, fps, size):
        w, h = size
        cmd = [exe, "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)

    def isOpened(self):
        return self.proc.poll() is None

    def write(self, frame):
        self.proc.stdin.write(frame.tobytes())

    def release(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        err = self.proc.stderr.read().decode(errors="replace").strip()
        if self.proc.returncode or err:
            log(f"ffmpeg (kod {self.proc.returncode}): {err}")


def open_video_writer(path, fps, size):
    base = os.path.splitext(path)[0]
    exe = find_ffmpeg()
    if exe:
        try:
            writer = FFmpegWriter(exe, base + ".mp4", fps, size)
            if writer.isOpened():
                return writer, base + ".mp4"
        except OSError as e:
            log(f"ffmpeg: {e!r}")
    for api, codec, ext in ((cv2.CAP_FFMPEG, "mp4v", ".mp4"),
                            (cv2.CAP_ANY, "MJPG", ".avi")):
        target = base + ext
        try:
            writer = cv2.VideoWriter(target, api, cv2.VideoWriter_fourcc(*codec), fps, size)
            if writer.isOpened():
                return writer, target
            writer.release()
        except Exception as e:
            log(f"VideoWriter {codec}: {e!r}")
    return None, None


class Recorder(threading.Thread):
    """Zapis wideo we własnym wątku: otwieranie kodera i kompresja nie spowalniają podglądu."""

    def __init__(self, path, fps, size, on_change):
        super().__init__(daemon=True)
        self.path, self.fps, self.size, self.on_change = path, fps, size, on_change
        self.q = queue.Queue(maxsize=15)

    def push(self, ts, frame):
        try:
            self.q.put_nowait((ts, frame))
        except queue.Full:
            pass  # brakujące klatki uzupełni powielanie wg znaczników czasu

    def finish(self):
        self.q.put(None)

    def run(self):
        writer, real_path = open_video_writer(self.path, self.fps, self.size)
        if writer is None:
            self.on_change(False, "Nie udało się utworzyć pliku wideo.")
            while self.q.get() is not None:
                pass
            return
        self.on_change(True, real_path)
        t0 = None
        written = 0
        error = None
        while True:
            item = self.q.get()
            if item is None:
                break
            if error:
                continue
            ts, frame = item
            h, w = frame.shape[:2]
            if (w, h) != self.size:
                if (w - w % 2, h - h % 2) == self.size:
                    frame = np.ascontiguousarray(frame[:self.size[1], :self.size[0]])
                else:
                    frame = letterbox(frame, self.size)
            if t0 is None:
                t0 = ts
            # klatki dopisywane wg zegara, żeby film miał rzeczywisty czas trwania
            due = int((ts - t0) * self.fps) + 1
            try:
                for _ in range(min(due - written, int(self.fps * 5))):
                    writer.write(frame)
            except OSError as e:
                error = e
                log(f"Zapis wideo przerwany: {e!r}")
            written = max(written, due)
        writer.release()
        self.on_change(False, real_path)


# --------------------------------------------------------------------------- wątek kamery

class CameraWorker(QtCore.QThread):
    """Przetwarzanie obrazu. Odczyt z kamery (z dekodowaniem MJPG) działa w osobnym wątku,
    więc filtry nie zmniejszają liczby klatek pobieranych z kamery."""
    frameReady = QtCore.Signal()
    opened = QtCore.Signal(int, int)
    failed = QtCore.Signal(str)
    fpsMeasured = QtCore.Signal(float)
    recordingChanged = QtCore.Signal(bool, str)

    def __init__(self, params):
        super().__init__()
        self.params = dict(params)
        self.version = 0
        self.frozen = False
        self.lock = threading.Lock()
        self.latest = None
        self.pending = False
        self._cmds = queue.Queue()
        self._running = True
        self._cap = None
        self._cap_thread = None
        self._cap_gen = 0
        self._cap_failed = False
        self._cap_fps = 30.0
        self._want_settings = False
        self._cond = threading.Condition()
        self._frame = None
        self._frame_ts = 0.0
        self._seq = 0
        self._raw = None
        self._acc = None
        self._cache = {}
        self._sharp = 0.0
        self._published = 0
        self._out_size = None
        self._recorder = None

    def send(self, *cmd):
        self._cmds.put(cmd)

    def stop(self):
        self._running = False
        self.wait(65000)

    # --- wątek odczytu z kamery
    def _capture_loop(self, cap, gen):
        fails = 0
        n = 0
        t0 = time.time()
        while self._running and gen == self._cap_gen:
            if self._want_settings:
                self._want_settings = False
                cap.set(cv2.CAP_PROP_SETTINGS, 1)  # okno sterownika otwiera się w osobnym wątku
            ok, frame = cap.read()
            if not ok or frame is None:
                fails += 1
                if fails > 60:
                    self._cap_failed = True
                    return
                time.sleep(0.03)
                continue
            fails = 0
            now = time.time()
            with self._cond:
                self._frame, self._frame_ts = frame, now
                self._seq += 1
                self._cond.notify()
            n += 1
            if now - t0 >= 2.0:
                self._cap_fps = n / (now - t0)
                n = 0
                t0 = now

    # --- wątek przetwarzania
    def run(self):
        last_seq = self._seq
        last_ver = -1
        frames = 0
        t0 = time.time()
        while self._running:
            try:
                self._process_commands()
                if self._cap is None:
                    time.sleep(0.05)
                    continue
                if self._cap_failed:
                    self._stop_recording()
                    self._close()
                    self.failed.emit("Utracono obraz z kamery (odłączona?).")
                    continue
                if self.frozen:
                    if self._raw is not None and last_ver != self.version:
                        last_ver = self.version
                        self._publish(self._raw, None)
                    else:
                        time.sleep(0.02)
                    continue
                with self._cond:
                    if self._seq == last_seq:
                        self._cond.wait(0.1)
                    if self._seq == last_seq:
                        continue
                    frame, ts, last_seq = self._frame, self._frame_ts, self._seq
                frame = self._average(frame)
                self._raw = frame
                last_ver = self.version
                self._publish(frame, ts)
                frames += 1
                dt = time.time() - t0
                if dt >= 1.0:
                    self.fpsMeasured.emit(frames / dt)
                    frames = 0
                    t0 = time.time()
            except Exception:
                log("Wątek kamery:\n" + traceback.format_exc())
                time.sleep(0.2)
        self._stop_recording(wait=True)
        self._close()

    def _process_commands(self):
        while True:
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                return
            name, args = cmd[0], cmd[1:]
            if name == "open":
                self._open(*args)
            elif name == "close":
                self._stop_recording()
                self._close()
            elif name == "settings":
                self._want_settings = self._cap is not None
            elif name == "rec_start":
                self._start_recording(*args)
            elif name == "rec_stop":
                self._stop_recording()

    def _open(self, index, width, height):
        self._stop_recording()
        self._close()
        mjpg = cv2.VideoWriter_fourcc(*"MJPG")
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW, [cv2.CAP_PROP_FOURCC, mjpg,
                                                      cv2.CAP_PROP_FRAME_WIDTH, width,
                                                      cv2.CAP_PROP_FRAME_HEIGHT, height])
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not cap.isOpened():
            cap.release()
            self.failed.emit("Nie można otworzyć kamery.")
            return
        frame = None
        for _ in range(40):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
                break
            time.sleep(0.05)
        if frame is None:
            cap.release()
            self.failed.emit("Kamera nie zwraca obrazu - może jest zajęta przez inny program "
                             "(np. Digital Viewer)?")
            return
        self._cap = cap
        self._cap_failed = False
        self._acc = None
        self._raw = None
        self.frozen = False
        self._cap_gen += 1
        self._cap_thread = threading.Thread(target=self._capture_loop, args=(cap, self._cap_gen), daemon=True)
        self._cap_thread.start()
        self.opened.emit(frame.shape[1], frame.shape[0])

    def _close(self):
        if self._cap is None:
            return
        self._cap_gen += 1
        if self._cap_thread is not None:
            self._cap_thread.join(3.0)
            self._cap_thread = None
        self._cap.release()
        self._cap = None

    def _average(self, frame):
        n = int(self.params.get("avg", 1))
        if n <= 1:
            self._acc = None
            return frame
        if self._acc is None or self._acc.shape != frame.shape:
            self._acc = frame.astype(np.float32)
        else:
            cv2.accumulateWeighted(frame, self._acc, 1.0 / n)
        return cv2.convertScaleAbs(self._acc)

    def _publish(self, frame, ts):
        out = process_frame(frame, self.params, self._cache)
        if self._published % 3 == 0:
            self._sharp = sharpness(frame)
        self._published += 1
        h, w = out.shape[:2]
        self._out_size = (w, h)
        if ts is not None and self._recorder is not None:
            self._recorder.push(ts, out)
        bgra = cv2.cvtColor(out, cv2.COLOR_BGR2BGRA)
        img = QtGui.QImage(bgra.data, w, h, bgra.strides[0], QtGui.QImage.Format.Format_RGB32).copy()
        with self.lock:
            self.latest = (img, self._sharp)
            if self.pending:
                return
            self.pending = True
        self.frameReady.emit()

    def _start_recording(self, path):
        self._stop_recording()
        if self._cap is None or self._out_size is None:
            self.recordingChanged.emit(False, "Brak obrazu do nagrania.")
            return
        w, h = self._out_size
        fps = float(min(60, max(5, round(self._cap_fps))))
        self._recorder = Recorder(path, fps, (w - w % 2, h - h % 2), self.recordingChanged.emit)
        self._recorder.start()

    def _stop_recording(self, wait=False):
        rec, self._recorder = self._recorder, None
        if rec is not None:
            rec.finish()
            if wait:
                rec.join(60.0)


# --------------------------------------------------------------------------- nakładki

def nice_step(x):
    """Największa wartość 1/2/5 x 10^n nie większa od x."""
    if x <= 0:
        return 0.0
    base = 10.0 ** math.floor(math.log10(x))
    for m in (5, 2, 1):
        if m * base <= x * (1 + 1e-9):
            return m * base
    return base


def fmt_mm(mm):
    if mm < 1:
        return f"{round(mm * 1000, 3):g} µm"
    return f"{round(mm, 3):g} mm"


def fmt_len(px, ppmm):
    if not ppmm:
        return f"{px:.1f} px"
    mm = px / ppmm
    if mm < 1:
        return f"{mm * 1000:.1f} µm"
    if mm < 100:
        return f"{mm:.3f} mm"
    return f"{mm:.1f} mm"


def fmt_area(r_px, ppmm):
    a = math.pi * (r_px / ppmm) ** 2
    if a < 0.01:
        return f"{a * 1e6:.0f} µm²"
    return f"{a:.4f} mm²"


def paint_overlays(p, iw, ih, s, tx, ty, area, k, ov, measures, ppmm):
    """Rysuje siatkę, krzyż, pomiary i podziałkę. Punkty pomiarów są we współrzędnych obrazu,
    (s, tx, ty) mapują obraz na powierzchnię rysowania, k skaluje grubość linii i czcionkę."""
    col = QtGui.QColor(ov["color"])
    shadow = QtGui.QColor(0, 0, 0, 160)

    def S(x, y):
        return QPointF(x * s + tx, y * s + ty)

    def stroke(draw, width=1.5, color=None):
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QtGui.QPen(shadow, (width + 2) * k, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        draw()
        p.setPen(QtGui.QPen(color or col, width * k, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        draw()

    font = QtGui.QFont("Segoe UI")
    font.setPixelSize(max(9, round(13 * k)))
    font.setBold(True)
    p.setFont(font)
    fm = QtGui.QFontMetricsF(font)

    def label(pt, text, topleft=False, color=None):
        w = fm.horizontalAdvance(text) + 12 * k
        h = fm.height() + 4 * k
        box = QRectF(pt.x(), pt.y(), w, h) if topleft else QRectF(pt.x() - w / 2, pt.y() - h / 2, w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(0, 0, 0, 170))
        p.drawRoundedRect(box, 4 * k, 4 * k)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(color or col)
        p.drawText(box, ALIGN_CENTER, text)

    vis = QRectF(tx, ty, iw * s, ih * s).intersected(area)
    if vis.isEmpty():
        return

    p.save()
    p.setClipRect(vis)
    if ov.get("grid"):
        gcol = QtGui.QColor(col)
        gcol.setAlpha(110)
        p.setPen(QtGui.QPen(gcol, max(1.0, k)))
        cx, cy = iw / 2, ih / 2
        grid_text = None
        if ppmm:
            step_mm = nice_step(iw / ppmm / 8)
            step = step_mm * ppmm
            nx, ny = int(cx // step) + 1, int(cy // step) + 1
            xs = [cx + i * step for i in range(-nx, nx + 1)]
            ys = [cy + i * step for i in range(-ny, ny + 1)]
            grid_text = f"Siatka: {fmt_mm(step_mm)}"
        else:
            xs = [iw * i / 10 for i in range(1, 10)]
            ys = [ih * i / 10 for i in range(1, 10)]
        for x in xs:
            p.drawLine(S(x, 0), S(x, ih))
        for y in ys:
            p.drawLine(S(0, y), S(iw, y))
        if grid_text:
            label(QPointF(vis.left() + 8 * k, vis.top() + 8 * k), grid_text, topleft=True)
    if ov.get("cross"):
        c = S(iw / 2, ih / 2)
        r = 18 * k

        def draw_cross():
            p.drawLine(S(0, ih / 2), S(iw, ih / 2))
            p.drawLine(S(iw / 2, 0), S(iw / 2, ih))
            p.drawEllipse(c, r, r)
        stroke(draw_cross, 1.0)
    p.restore()

    for m in measures:
        a = S(m["p1"].x(), m["p1"].y())
        b = S(m["p2"].x(), m["p2"].y())
        dx, dy = m["p2"].x() - m["p1"].x(), m["p2"].y() - m["p1"].y()
        length = math.hypot(dx, dy)
        if m["type"] == "circle":
            R = length * s

            def draw_circle():
                p.drawEllipse(a, R, R)
                p.drawLine(a, b)
            stroke(draw_circle, 1.6)
            text = f"⌀ {fmt_len(2 * length, ppmm)}"
            if ppmm and length > 0:
                text += f"   pole {fmt_area(length, ppmm)}"
            label(QPointF(a.x(), a.y() - R - 14 * k), text)
        else:
            calib_col = QtGui.QColor(90, 220, 255) if m.get("calib") else None
            ux, uy = (-dy / length, dx / length) if length > 0 else (0.0, 0.0)
            t = 6 * k

            def draw_line():
                p.drawLine(a, b)
                for q in (a, b):
                    p.drawLine(QPointF(q.x() + ux * t, q.y() + uy * t), QPointF(q.x() - ux * t, q.y() - uy * t))
            stroke(draw_line, 1.6, calib_col)
            if m.get("calib"):
                text = f"Kalibracja: {length:.1f} px"
            else:
                text = f"{fmt_len(length, ppmm)}   {math.degrees(math.atan2(-dy, dx)) % 180:.1f}°"
            mid = QPointF((a.x() + b.x()) / 2 + ux * 18 * k, (a.y() + b.y()) / 2 + uy * 18 * k)
            label(mid, text, color=calib_col)

    if ov.get("scalebar") and ppmm:
        bar_mm = nice_step(150 * k / (ppmm * s))
        bar_px = bar_mm * ppmm * s
        if bar_px >= 4:
            x2 = vis.right() - 20 * k
            x1 = x2 - bar_px
            y = vis.bottom() - 22 * k

            def draw_bar():
                p.drawLine(QPointF(x1, y), QPointF(x2, y))
                p.drawLine(QPointF(x1, y - 5 * k), QPointF(x1, y + 5 * k))
                p.drawLine(QPointF(x2, y - 5 * k), QPointF(x2, y + 5 * k))
            stroke(draw_bar, 3)
            label(QPointF((x1 + x2) / 2, y - 17 * k), fmt_mm(bar_mm))


# --------------------------------------------------------------------------- widok obrazu

class Viewer(QtWidgets.QWidget):
    cursorInfo = QtCore.Signal(str)
    zoomChanged = QtCore.Signal(float)
    calibLine = QtCore.Signal(float)
    pointPicked = QtCore.Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.img = None
        self.s, self.tx, self.ty = 1.0, 0.0, 0.0
        self.fit_mode = True
        self.tool = "pan"
        self.measures = []
        self.cur = None
        self.pan_start = None
        self.ov = {"cross": False, "grid": False, "scalebar": True, "color": QtGui.QColor(255, 220, 0)}
        self.ppmm = None
        self.frozen = False
        self.rec_text = ""
        self.message = "Uruchamianie…"
        self.hint = ""
        self.flash = 0
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(320, 240)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.set_tool("pan")

    # --- obraz i widok
    def set_image(self, img):
        old = self.img
        self.img = img
        if old is None or old.size() != img.size():
            if self.fit_mode or old is None:
                self.fit()
            else:
                self.tx = (self.width() - img.width() * self.s) / 2
                self.ty = (self.height() - img.height() * self.s) / 2
                self._clamp()
        self.update()

    def clear_image(self, message):
        self.img = None
        self.cur = None
        self.message = message
        self.update()

    def fit(self):
        self.fit_mode = True
        if self.img is None:
            return
        iw, ih = self.img.width(), self.img.height()
        self.s = min(self.width() / iw, self.height() / ih)
        self.tx = (self.width() - iw * self.s) / 2
        self.ty = (self.height() - ih * self.s) / 2
        self.zoomChanged.emit(self.s)
        self.update()

    def set_zoom(self, s, anchor=None):
        if self.img is None:
            return
        s = max(0.05, min(50.0, s))
        if anchor is None:
            anchor = QPointF(self.width() / 2, self.height() / 2)
        ix, iy = (anchor.x() - self.tx) / self.s, (anchor.y() - self.ty) / self.s
        self.s = s
        self.tx, self.ty = anchor.x() - ix * s, anchor.y() - iy * s
        self.fit_mode = False
        self._clamp()
        self.zoomChanged.emit(s)
        self.update()

    def _clamp(self):
        if self.img is None:
            return
        iw, ih = self.img.width() * self.s, self.img.height() * self.s
        W, H = self.width(), self.height()
        self.tx = (W - iw) / 2 if iw <= W else min(0.0, max(W - iw, self.tx))
        self.ty = (H - ih) / 2 if ih <= H else min(0.0, max(H - ih, self.ty))

    def to_img(self, pos):
        return QPointF((pos.x() - self.tx) / self.s, (pos.y() - self.ty) / self.s)

    def _clamp_pt(self, pt):
        return QPointF(min(max(pt.x(), 0.0), float(self.img.width())),
                       min(max(pt.y(), 0.0), float(self.img.height())))

    def set_tool(self, tool):
        self.tool = tool
        self.cur = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if tool == "pan" else Qt.CursorShape.CrossCursor)
        self.update()

    def do_flash(self):
        self.flash = 110
        self.update()
        QtCore.QTimer.singleShot(120, self._end_flash)

    def _end_flash(self):
        self.flash = 0
        self.update()

    # --- zdarzenia
    def resizeEvent(self, e):
        if self.fit_mode:
            self.fit()
        else:
            self._clamp()

    def wheelEvent(self, e):
        d = e.angleDelta().y()
        if d and self.img is not None:
            self.set_zoom(self.s * (1.25 ** (d / 120)), e.position())

    def mousePressEvent(self, e):
        pos = e.position()
        left = e.button() == Qt.MouseButton.LeftButton
        if e.button() == Qt.MouseButton.MiddleButton or (left and (self.tool == "pan" or self.img is None)):
            self.pan_start = (pos, self.tx, self.ty)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif left:
            pt = self._clamp_pt(self.to_img(pos))
            if self.tool == "wb":
                self.pointPicked.emit(pt.x(), pt.y())
            else:
                self.cur = {"type": "circle" if self.tool == "circle" else "line",
                            "p1": pt, "p2": QPointF(pt), "calib": self.tool == "calib"}
            self.update()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self.pan_start:
            p0, tx0, ty0 = self.pan_start
            self.tx, self.ty = tx0 + pos.x() - p0.x(), ty0 + pos.y() - p0.y()
            self._clamp()
            if (self.tx, self.ty) != (tx0, ty0):
                self.fit_mode = False
            self.update()
        elif self.cur is not None and self.img is not None:
            self.cur["p2"] = self._clamp_pt(self.to_img(pos))
            self.update()
        self._emit_cursor(pos)

    def mouseReleaseEvent(self, e):
        if self.pan_start and e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self.pan_start = None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.tool == "pan" else Qt.CursorShape.CrossCursor)
        if self.cur is not None and e.button() == Qt.MouseButton.LeftButton:
            m, self.cur = self.cur, None
            length = math.hypot(m["p2"].x() - m["p1"].x(), m["p2"].y() - m["p1"].y())
            if length >= 2:
                if m["calib"]:
                    self.calibLine.emit(length)
                else:
                    self.measures.append(m)
            self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.tool == "pan" and self.img is not None:
            if self.fit_mode:
                self.set_zoom(1.0, e.position())
            else:
                self.fit()

    def leaveEvent(self, e):
        self.cursorInfo.emit("")

    def contextMenuEvent(self, e):
        menu = QtWidgets.QMenu(self)
        menu.addAction("Dopasuj do okna", self.fit)
        menu.addAction("Powiększenie 100%", lambda: self.set_zoom(1.0, QPointF(e.pos())))
        menu.addSeparator()
        a1 = menu.addAction("Usuń ostatni pomiar", self.remove_last)
        a2 = menu.addAction("Usuń wszystkie pomiary", self.clear_measures)
        a1.setEnabled(bool(self.measures))
        a2.setEnabled(bool(self.measures))
        menu.exec(e.globalPos())

    def remove_last(self):
        if self.measures:
            self.measures.pop()
            self.update()

    def clear_measures(self):
        self.measures.clear()
        self.update()

    def _emit_cursor(self, pos):
        if self.img is None:
            return
        pt = self.to_img(pos)
        x, y = int(pt.x()), int(pt.y())
        if 0 <= x < self.img.width() and 0 <= y < self.img.height():
            c = self.img.pixelColor(x, y)
            text = f"x {x}  y {y}   RGB {c.red()}, {c.green()}, {c.blue()}"
            if self.ppmm:
                text += f"   ({x / self.ppmm:.3f}; {y / self.ppmm:.3f} mm)"
        else:
            text = ""
        self.cursorInfo.emit(text)

    def _badge(self, p, text, pt, color, center=False):
        f = QtGui.QFont("Segoe UI")
        f.setPixelSize(14)
        f.setBold(True)
        p.setFont(f)
        fm = QtGui.QFontMetricsF(f)
        w, h = fm.horizontalAdvance(text) + 20, fm.height() + 10
        box = QRectF(pt.x() - w / 2 if center else pt.x(), pt.y(), w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(0, 0, 0, 180))
        p.drawRoundedRect(box, 6, 6)
        p.setPen(color)
        p.drawText(box, ALIGN_CENTER, text)
        return box

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(16, 16, 16))
        if self.img is None:
            p.setPen(QtGui.QColor(190, 190, 190))
            f = p.font()
            f.setPointSize(12)
            p.setFont(f)
            p.drawText(QRectF(self.rect().adjusted(30, 30, -30, -30)), ALIGN_CENTER | WORD_WRAP, self.message)
            return
        iw, ih = self.img.width(), self.img.height()
        target = QRectF(self.tx, self.ty, iw * self.s, ih * self.s)
        vis = target.intersected(QRectF(self.rect()))
        if not vis.isEmpty():
            src = QRectF((vis.x() - self.tx) / self.s, (vis.y() - self.ty) / self.s,
                         vis.width() / self.s, vis.height() / self.s)
            p.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, self.s < 3)
            p.drawImage(vis, self.img, src)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        measures = self.measures + ([self.cur] if self.cur else [])
        paint_overlays(p, iw, ih, self.s, self.tx, self.ty, QRectF(self.rect()), 1.0, self.ov, measures, self.ppmm)
        y = 12
        if self.frozen:
            y = self._badge(p, "❚❚  ZAMROŻONY", QPointF(12, y), QtGui.QColor(110, 190, 255)).bottom() + 6
        if self.rec_text:
            self._badge(p, self.rec_text, QPointF(12, y), QtGui.QColor(255, 80, 80))
        if self.hint:
            self._badge(p, self.hint, QPointF(self.width() / 2, 12), QtGui.QColor(255, 230, 120), center=True)
        if self.flash:
            p.fillRect(self.rect(), QtGui.QColor(255, 255, 255, self.flash))


# --------------------------------------------------------------------------- elementy panelu

class SliderRow(QtCore.QObject):
    def __init__(self, grid, row, label, lo, hi, step, default, fmt, on_change, tip=""):
        super().__init__()
        self.step, self.default, self.fmt, self.on_change = step, default, fmt, on_change
        self.lbl = QtWidgets.QLabel(label)
        self.sl = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.sl.setRange(round(lo / step), round(hi / step))
        self.sl.setValue(round(default / step))
        self.val = QtWidgets.QLabel()
        self.val.setMinimumWidth(50)
        self.val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tip = (tip + "\n" if tip else "") + "Dwuklik na suwaku - wartość domyślna"
        self.lbl.setToolTip(tip)
        self.sl.setToolTip(tip)
        grid.addWidget(self.lbl, row, 0)
        grid.addWidget(self.sl, row, 1)
        grid.addWidget(self.val, row, 2)
        self.sl.valueChanged.connect(self._changed)
        self.sl.installEventFilter(self)
        self._show()

    def value(self):
        return round(self.sl.value() * self.step, 4)

    def set_value(self, v):
        self.sl.blockSignals(True)
        self.sl.setValue(round(v / self.step))
        self.sl.blockSignals(False)
        self._show()

    def _show(self):
        self.val.setText(self.fmt(self.value()))

    def _changed(self, _):
        self._show()
        self.on_change(self.value())

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Type.MouseButtonDblClick:
            self.sl.setValue(round(self.default / self.step))
            return True
        return False


class CalibDialog(QtWidgets.QDialog):
    def __init__(self, parent, px, names, current):
        super().__init__(parent)
        self.setWindowTitle("Kalibracja skali")
        form = QtWidgets.QFormLayout(self)
        info = QtWidgets.QLabel(f"Narysowany odcinek ma <b>{px:.1f} px</b>.<br>"
                                "Podaj jego rzeczywistą długość.")
        form.addRow(info)
        self.name = QtWidgets.QComboBox()
        self.name.setEditable(True)
        self.name.addItems(names)
        self.name.setCurrentText(current or f"Powiększenie {len(names) + 1}")
        form.addRow("Nazwa profilu:", self.name)
        row = QtWidgets.QHBoxLayout()
        self.length = QtWidgets.QDoubleSpinBox()
        self.length.setRange(0.001, 100000)
        self.length.setDecimals(3)
        self.length.setValue(1.0)
        self.unit = QtWidgets.QComboBox()
        self.unit.addItems(["mm", "µm"])
        row.addWidget(self.length, 1)
        row.addWidget(self.unit)
        form.addRow("Rzeczywista długość:", row)
        tip = QtWidgets.QLabel("Profil dotyczy jednego ustawienia pokrętła powiększenia - "
                               "dla innych ustawień zrób osobne profile.")
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #9a9a9a;")
        form.addRow(tip)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                             | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.length.setFocus()
        self.length.selectAll()

    def values(self):
        mm = self.length.value() / (1000.0 if self.unit.currentIndex() == 1 else 1.0)
        return self.name.currentText().strip(), mm


# --------------------------------------------------------------------------- ustawienia

def load_settings():
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_params(saved):
    p = dict(DEFAULT_PARAMS)
    p["wb"] = list(DEFAULT_PARAMS["wb"])
    if not isinstance(saved, dict):
        return p
    for k, default in DEFAULT_PARAMS.items():
        if k not in saved:
            continue
        try:
            v = saved[k]
            if isinstance(default, bool):
                p[k] = bool(v)
            elif isinstance(default, int):
                p[k] = int(v)
            elif isinstance(default, float):
                p[k] = float(v)
            elif isinstance(default, list) and len(v) == 3:
                p[k] = [float(x) for x in v]
        except (TypeError, ValueError):
            pass
    return p


HELP_TEXT = """Mysz:
  • kółko - przybliżanie / oddalanie w miejscu kursora
  • przeciąganie (lewy lub środkowy przycisk) - przesuwanie obrazu
  • dwuklik - dopasuj do okna / 100%
  • prawy przycisk - menu (zoom, usuwanie pomiarów)

Klawisze:
  S - zdjęcie            Ctrl+C - kopiuj obraz do schowka
  R - nagrywanie start/stop      Spacja - zamroź / wznów obraz
  [  ]  (lub Ctrl+←/→) - obrót o 90°      ,  .  - obrót o 1°
  H / V - odbicie poziome / pionowe
  0 - dopasuj      1 - 100%      +  /  -  - zoom
  M - linijka      O - okrąg      Delete - usuń ostatni pomiar
  Esc - przesuwanie / anuluj / wyjście z pełnego ekranu
  K - krzyż      G - siatka      B - podziałka
  F11 - pełny ekran      P - pokaż/ukryj panel

Pomiary w mm / µm:
Kliknij „Kalibruj…” i przeciągnij linię wzdłuż znanego odcinka
(np. 1 mm na linijce lub szkiełku kalibracyjnym), potem wpisz jego długość.
Kalibracja dotyczy danego ustawienia pokrętła powiększenia -
dla każdego ustawienia zrób osobny profil.

Ostrość:
Pasek „Ostrość” na dole pokazuje ostrość środka obrazu względem najlepszej
z ostatnich sekund - kręć pokrętłem ostrości, aż dojdzie do 100%.

Ustawienia sprzętowe (ekspozycja, balans bieli, jasność LED - jeśli sterownik
to obsługuje) są pod przyciskiem „Ustawienia sterownika kamery”.
"""


# --------------------------------------------------------------------------- okno główne

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(app_icon())
        self.cfg = load_settings()
        self.params = load_params(self.cfg.get("params"))
        self.calibs = {k: v for k, v in self.cfg.get("calibrations", {}).items()
                       if isinstance(v, dict) and v.get("ppmm") and v.get("w")}
        self.save_dir = self.cfg.get("save_dir") or default_save_dir()
        self.cam_names = []
        self.cam_size = None
        self.open_key = None
        self.requested_size = None
        self.sharp_hist = deque()
        self.last_sharp_ui = 0.0
        self.rec_t0 = None
        self.rec_pending = False
        self.was_maximized = False

        self.viewer = Viewer()
        ov = self.cfg.get("overlay", {})
        for key, default in (("cross", False), ("grid", False), ("scalebar", True)):
            self.viewer.ov[key] = bool(ov.get(key, default))
        self.viewer.ov["color"] = QtGui.QColor(ov.get("color", "#ffdc00"))
        self.setCentralWidget(self.viewer)

        self.worker = CameraWorker(self.params)
        self.worker.frameReady.connect(self.on_frame)
        self.worker.opened.connect(self.on_opened)
        self.worker.failed.connect(self.on_failed)
        self.worker.fpsMeasured.connect(lambda f: self.lbl_fps.setText(f"{f:.0f} kl/s"))
        self.worker.recordingChanged.connect(self.on_recording)

        self.viewer.cursorInfo.connect(lambda t: self.lbl_pos.setText(t))
        self.viewer.zoomChanged.connect(lambda s: self.lbl_zoom.setText(f"Zoom {s * 100:.0f}%"))
        self.viewer.calibLine.connect(self.on_calib_line)
        self.viewer.pointPicked.connect(self.on_wb_point)

        self._make_actions()
        self._make_panel()
        self._make_toolbar()
        self._make_statusbar()
        self._sync_widgets()

        self.rec_timer = QtCore.QTimer(self)
        self.rec_timer.setInterval(500)
        self.rec_timer.timeout.connect(self._tick_rec)

        geom = self.cfg.get("geometry")
        if geom:
            self.restoreGeometry(QtCore.QByteArray.fromBase64(geom.encode()))
        else:
            self.resize(1400, 860)
        state = self.cfg.get("state")
        if state:
            self.restoreState(QtCore.QByteArray.fromBase64(state.encode()))

        self.worker.start()
        QtCore.QTimer.singleShot(50, self.refresh_cameras)

    # ------------------------------------------------------------------ budowa UI
    def _act(self, text, keys=None, slot=None, checkable=False, tip=None):
        a = QtGui.QAction(text, self)
        keys = [keys] if isinstance(keys, str) else (keys or [])
        if keys:
            a.setShortcuts([QtGui.QKeySequence(k) for k in keys])
        a.setCheckable(checkable)
        a.setToolTip(f"{tip or text}" + (f"  [{' / '.join(keys)}]" if keys else ""))
        if slot is not None:
            if checkable:
                a.triggered.connect(lambda checked, f=slot: f(checked))
            else:
                a.triggered.connect(lambda checked=False, f=slot: f())
        self.addAction(a)
        return a

    def _make_actions(self):
        v = self.viewer
        self.a_snap = self._act("📷 Zdjęcie", "S", self.take_snapshot, tip="Zapisz zdjęcie")
        self.a_copy = self._act("Kopiuj", "Ctrl+C", self.copy_image, tip="Kopiuj obraz do schowka")
        self.a_rec = self._act("⏺ Nagrywaj", "R", self.toggle_recording, checkable=True,
                               tip="Nagrywanie wideo (start/stop)")
        self.a_freeze = self._act("⏸ Zamroź", "Space", self.set_frozen, checkable=True,
                                  tip="Zamroź / wznów obraz")
        self.a_rot_l = self._act("⟲ 90°", ["[", "Ctrl+Left"], lambda: self.rotate90(-1), tip="Obróć w lewo o 90°")
        self.a_rot_r = self._act("⟳ 90°", ["]", "Ctrl+Right"], lambda: self.rotate90(1), tip="Obróć w prawo o 90°")
        self.a_flip_h = self._act("⇆ Odbij", "H", lambda c: self.set_param("flip_h", c), checkable=True,
                                  tip="Odbicie lustrzane w poziomie")
        self.a_flip_v = self._act("⇅ Odbij", "V", lambda c: self.set_param("flip_v", c), checkable=True,
                                  tip="Odbicie lustrzane w pionie")
        self._act("Obrót -1°", ",", lambda: self.nudge_angle(-1))
        self._act("Obrót +1°", ".", lambda: self.nudge_angle(1))
        self.a_fit = self._act("⤢ Dopasuj", "0", v.fit, tip="Dopasuj obraz do okna")
        self.a_100 = self._act("1:1", "1", lambda: v.set_zoom(1.0), tip="Powiększenie 100% (piksel w piksel)")
        self.a_zin = self._act("＋", ["+", "="], lambda: v.set_zoom(v.s * 1.25), tip="Przybliż")
        self.a_zout = self._act("－", "-", lambda: v.set_zoom(v.s / 1.25), tip="Oddal")
        self.a_pan = self._act("✋ Przesuń", None, lambda c: self.set_tool("pan"), checkable=True,
                               tip="Przesuwanie obrazu")
        self.a_line = self._act("📏 Linijka", "M", lambda c: self.set_tool("line"), checkable=True,
                                tip="Pomiar odległości (przeciągnij)")
        self.a_circle = self._act("◯ Okrąg", "O", lambda c: self.set_tool("circle"), checkable=True,
                                  tip="Pomiar średnicy (przeciągnij od środka)")
        group = QtGui.QActionGroup(self)
        group.setExclusionPolicy(QtGui.QActionGroup.ExclusionPolicy.ExclusiveOptional)
        for a in (self.a_pan, self.a_line, self.a_circle):
            group.addAction(a)
        self.a_pan.setChecked(True)
        self.a_cross = self._act("✛ Krzyż", "K", lambda c: self.set_overlay("cross", c), checkable=True,
                                 tip="Krzyż na środku obrazu")
        self.a_grid = self._act("▦ Siatka", "G", lambda c: self.set_overlay("grid", c), checkable=True,
                                tip="Siatka (w mm po kalibracji)")
        self.a_scale = self._act("▬ Podziałka", "B", lambda c: self.set_overlay("scalebar", c), checkable=True,
                                 tip="Podziałka skali (wymaga kalibracji)")
        self.a_full = self._act("⛶ Pełny ekran", "F11", self.toggle_fullscreen)
        self._act("Esc", "Esc", self.on_escape)
        self._act("Usuń ostatni pomiar", "Delete", v.remove_last)
        self.a_help = self._act("❔ Pomoc", "F1", self.show_help, tip="Skróty i wskazówki")

    def _tb(self, action):
        b = QtWidgets.QToolButton()
        b.setDefaultAction(action)
        b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        b.setMinimumHeight(28)
        return b

    def _row(self, *widgets):
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        for w in widgets:
            if isinstance(w, QtWidgets.QLayout):
                row.addLayout(w)
            elif isinstance(w, tuple):
                row.addWidget(w[0], w[1])
            else:
                row.addWidget(w)
        return row

    def _group(self, layout, title):
        g = QtWidgets.QGroupBox(title)
        gl = QtWidgets.QVBoxLayout(g)
        gl.setSpacing(6)
        layout.addWidget(g)
        return gl

    def _hint_label(self, text):
        lbl = QtWidgets.QLabel(text)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color: #9a9a9a;")
        return lbl

    def _make_panel(self):
        body = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(body)
        lay.setSpacing(8)

        # --- kamera
        gl = self._group(lay, "Kamera")
        self.cb_cam = QtWidgets.QComboBox()
        btn_refresh = QtWidgets.QToolButton()
        btn_refresh.setText("⟳")
        btn_refresh.setToolTip("Odśwież listę kamer")
        btn_refresh.clicked.connect(self.refresh_cameras)
        gl.addLayout(self._row((self.cb_cam, 1), btn_refresh))
        self.cb_res = QtWidgets.QComboBox()
        gl.addLayout(self._row(QtWidgets.QLabel("Rozdzielczość:"), (self.cb_res, 1)))
        btn_drv = QtWidgets.QPushButton("Ustawienia sterownika kamery…")
        btn_drv.setToolTip("Ekspozycja, jasność, balans bieli itp. - okno sterownika kamery")
        btn_drv.clicked.connect(lambda: self.worker.send("settings"))
        gl.addWidget(btn_drv)
        self.cb_cam.currentIndexChanged.connect(self.on_camera_changed)
        self.cb_res.currentIndexChanged.connect(lambda _: self.open_camera())

        # --- orientacja
        gl = self._group(lay, "Orientacja obrazu")
        gl.addLayout(self._row(self._tb(self.a_rot_l), self._tb(self.a_rot_r),
                               self._tb(self.a_flip_h), self._tb(self.a_flip_v)))
        self.sl_angle = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.sl_angle.setRange(-360, 360)
        self.sl_angle.setToolTip("Dowolny kąt obrotu (co 0,5°). Dwuklik - 0°")
        self.sp_angle = QtWidgets.QDoubleSpinBox()
        self.sp_angle.setRange(-180, 180)
        self.sp_angle.setSingleStep(0.5)
        self.sp_angle.setDecimals(1)
        self.sp_angle.setSuffix("°")
        self.sp_angle.setWrapping(True)
        self.sl_angle.valueChanged.connect(lambda val: self.sp_angle.setValue(val / 2))
        self.sp_angle.valueChanged.connect(self.on_angle)
        self.sl_angle.installEventFilter(self)
        gl.addLayout(self._row(QtWidgets.QLabel("Kąt:"), (self.sl_angle, 1), self.sp_angle))
        self.lbl_orient = self._hint_label("")
        btn_reset_or = QtWidgets.QPushButton("Resetuj")
        btn_reset_or.clicked.connect(self.reset_orientation)
        gl.addLayout(self._row((self.lbl_orient, 1), btn_reset_or))

        # --- powiększenie
        gl = self._group(lay, "Powiększenie cyfrowe")
        gl.addLayout(self._row(self._tb(self.a_zout), self._tb(self.a_fit), self._tb(self.a_100), self._tb(self.a_zin)))
        gl.addWidget(self._hint_label("Kółko myszy - zoom w miejscu kursora, przeciąganie - przesuwanie, "
                                      "dwuklik - dopasuj / 100%."))

        # --- korekcja obrazu
        gl = self._group(lay, "Korekcja obrazu")
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(6)
        pct = lambda val: f"{val * 100:.0f}%"
        specs = [
            ("brightness", "Jasność", -100, 100, 1, 0, lambda val: f"{val:+.0f}", ""),
            ("contrast", "Kontrast", 0.2, 3.0, 0.05, 1.0, pct, ""),
            ("gamma", "Gamma", 0.2, 3.0, 0.05, 1.0, lambda val: f"{val:.2f}", "Rozjaśnia/przyciemnia półcienie"),
            ("saturation", "Nasycenie", 0.0, 3.0, 0.05, 1.0, pct, ""),
            ("sharpen", "Wyostrzenie", 0.0, 3.0, 0.1, 0.0, pct, ""),
            ("avg", "Odszumianie", 1, 16, 1, 1, lambda val: "wył." if val <= 1 else f"{val:.0f} kl.",
             "Uśrednianie kolejnych klatek: mniej szumu, ale ruch się rozmywa"),
        ]
        self.sliders = {}
        for row, (key, label, lo, hi, step, default, fmt, tip) in enumerate(specs):
            conv = int if key in ("brightness", "avg") else float
            self.sliders[key] = SliderRow(grid, row, label, lo, hi, step, default, fmt,
                                          lambda val, k=key, c=conv: self.set_param(k, c(val)), tip)
        gl.addLayout(grid)
        self.chk_clahe = QtWidgets.QCheckBox("Wzmocnienie detali (lokalny kontrast)")
        self.chk_gray = QtWidgets.QCheckBox("Skala szarości")
        self.chk_invert = QtWidgets.QCheckBox("Negatyw")
        for chk, key in ((self.chk_clahe, "clahe"), (self.chk_gray, "gray"), (self.chk_invert, "invert")):
            chk.toggled.connect(lambda c, k=key: self.set_param(k, c))
        gl.addWidget(self.chk_clahe)
        gl.addLayout(self._row(self.chk_gray, self.chk_invert))
        btn_wb = QtWidgets.QPushButton("Balans bieli: kliknij biały punkt")
        btn_wb.setToolTip("Kliknij potem na obrazie obszar, który powinien być biały lub szary")
        btn_wb.clicked.connect(self.start_wb)
        btn_wb_reset = QtWidgets.QPushButton("Reset")
        btn_wb_reset.clicked.connect(lambda: self.set_param("wb", [1.0, 1.0, 1.0]))
        gl.addLayout(self._row((btn_wb, 1), btn_wb_reset))
        btn_reset_img = QtWidgets.QPushButton("Resetuj korekcję obrazu")
        btn_reset_img.clicked.connect(self.reset_adjustments)
        gl.addWidget(btn_reset_img)

        # --- pomiary
        gl = self._group(lay, "Pomiary")
        gl.addLayout(self._row(self._tb(self.a_pan), self._tb(self.a_line), self._tb(self.a_circle)))
        self.cb_cal = QtWidgets.QComboBox()
        self.cb_cal.currentIndexChanged.connect(self.on_calibration_changed)
        gl.addLayout(self._row(QtWidgets.QLabel("Skala:"), (self.cb_cal, 1)))
        btn_cal = QtWidgets.QPushButton("Kalibruj…")
        btn_cal.setToolTip("Przeciągnij linię po znanym odcinku (np. 1 mm na linijce) i wpisz jego długość")
        btn_cal.clicked.connect(self.start_calibration)
        btn_cal_del = QtWidgets.QPushButton("Usuń profil")
        btn_cal_del.clicked.connect(self.delete_calibration)
        gl.addLayout(self._row(btn_cal, btn_cal_del))
        self.lbl_cal = self._hint_label("")
        gl.addWidget(self.lbl_cal)
        btn_clear = QtWidgets.QPushButton("Wyczyść pomiary")
        btn_clear.clicked.connect(self.viewer.clear_measures)
        gl.addWidget(btn_clear)

        # --- nakładki
        gl = self._group(lay, "Nakładki")
        gl.addLayout(self._row(self._tb(self.a_cross), self._tb(self.a_grid), self._tb(self.a_scale)))
        self.btn_color = QtWidgets.QPushButton()
        self.btn_color.clicked.connect(self.choose_color)
        gl.addLayout(self._row(QtWidgets.QLabel("Kolor nakładek:"), (self.btn_color, 1)))

        # --- zapis
        gl = self._group(lay, "Zdjęcia i wideo")
        self.lbl_dir = self._hint_label("")
        self.lbl_dir.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        gl.addWidget(self.lbl_dir)
        btn_dir = QtWidgets.QPushButton("Zmień folder…")
        btn_dir.clicked.connect(self.choose_dir)
        btn_open = QtWidgets.QPushButton("Otwórz folder")
        btn_open.clicked.connect(self.open_dir)
        gl.addLayout(self._row(btn_dir, btn_open))
        self.cb_fmt = QtWidgets.QComboBox()
        self.cb_fmt.addItems(["PNG (bez strat)", "JPG"])
        gl.addLayout(self._row(QtWidgets.QLabel("Format zdjęć:"), (self.cb_fmt, 1)))
        self.chk_export_ov = QtWidgets.QCheckBox("Dołączaj pomiary i nakładki do zdjęć")
        gl.addWidget(self.chk_export_ov)
        snap = self._tb(self.a_snap)
        rec = self._tb(self.a_rec)
        for b in (snap, rec):
            b.setMinimumHeight(36)
        gl.addLayout(self._row(snap, rec))
        gl.addLayout(self._row(self._tb(self.a_freeze), self._tb(self.a_copy)))

        lay.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        self.dock = QtWidgets.QDockWidget("Ustawienia", self)
        self.dock.setObjectName("panel")
        self.dock.setFeatures(QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetClosable
                              | QtWidgets.QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        self.dock.setWidget(scroll)
        self.dock.setMinimumWidth(330)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.a_panel = self.dock.toggleViewAction()
        self.a_panel.setText("☰ Panel")
        self.a_panel.setShortcut(QtGui.QKeySequence("P"))
        self.a_panel.setToolTip("Pokaż / ukryj panel ustawień  [P]")
        self.addAction(self.a_panel)

    def _make_toolbar(self):
        tb = self.addToolBar("Narzędzia")
        tb.setObjectName("toolbar")
        tb.setMovable(False)
        groups = [
            [self.a_snap, self.a_rec, self.a_freeze],
            [self.a_rot_l, self.a_rot_r, self.a_flip_h, self.a_flip_v],
            [self.a_zout, self.a_fit, self.a_100, self.a_zin],
            [self.a_pan, self.a_line, self.a_circle],
            [self.a_cross, self.a_grid, self.a_scale],
            [self.a_full, self.a_panel, self.a_help],
        ]
        for i, g in enumerate(groups):
            if i:
                tb.addSeparator()
            tb.addActions(g)

    def _make_statusbar(self):
        sb = self.statusBar()
        self.lbl_pos = QtWidgets.QLabel()
        self.lbl_pos.setMinimumWidth(330)
        self.lbl_rec = QtWidgets.QLabel()
        self.lbl_rec.setStyleSheet("color: #ff5050; font-weight: bold;")
        self.bar_sharp = QtWidgets.QProgressBar()
        self.bar_sharp.setRange(0, 100)
        self.bar_sharp.setFormat("Ostrość %p%")
        self.bar_sharp.setFixedWidth(150)
        self.bar_sharp.setToolTip("Ostrość środka obrazu względem najlepszej z ostatnich sekund.\n"
                                  "Kręć pokrętłem ostrości, aż dojdzie do 100%.")
        self.lbl_zoom = QtWidgets.QLabel()
        self.lbl_res = QtWidgets.QLabel()
        self.lbl_fps = QtWidgets.QLabel()
        for w in (self.lbl_pos, self.lbl_rec, self.bar_sharp, self.lbl_zoom, self.lbl_res, self.lbl_fps):
            sb.addPermanentWidget(w)

    def _sync_widgets(self):
        p = self.params
        for key, sl in self.sliders.items():
            sl.set_value(p[key])
        for chk, key in ((self.chk_clahe, "clahe"), (self.chk_gray, "gray"), (self.chk_invert, "invert")):
            chk.blockSignals(True)
            chk.setChecked(p[key])
            chk.blockSignals(False)
        self.a_flip_h.setChecked(p["flip_h"])
        self.a_flip_v.setChecked(p["flip_v"])
        self.sp_angle.blockSignals(True)
        self.sp_angle.setValue(p["angle"])
        self.sp_angle.blockSignals(False)
        self.sl_angle.blockSignals(True)
        self.sl_angle.setValue(round(p["angle"] * 2))
        self.sl_angle.blockSignals(False)
        self.a_cross.setChecked(self.viewer.ov["cross"])
        self.a_grid.setChecked(self.viewer.ov["grid"])
        self.a_scale.setChecked(self.viewer.ov["scalebar"])
        self.cb_fmt.setCurrentIndex(1 if self.cfg.get("img_format") == "jpg" else 0)
        self.chk_export_ov.setChecked(bool(self.cfg.get("export_overlays", False)))
        self._update_color_btn()
        self._update_dir_label()
        self._update_orient_label()
        self._fill_calib_combo(self.cfg.get("calibration"))

    # ------------------------------------------------------------------ kamera
    def refresh_cameras(self):
        i = self.cb_cam.currentIndex()
        prev = self.cam_names[i] if 0 <= i < len(self.cam_names) else self.cfg.get("camera")
        names = list_cameras()
        self.cam_names = names
        self.cb_cam.blockSignals(True)
        self.cb_cam.clear()
        self.cb_cam.addItems(names)
        if not names:
            self.cb_cam.blockSignals(False)
            self.open_key = None
            self.worker.send("close")
            self.viewer.clear_image("Nie znaleziono żadnej kamery.\n"
                                    "Podłącz mikroskop i kliknij ⟳ w panelu „Kamera”.")
            return
        self.cb_cam.setCurrentIndex(names.index(prev) if prev in names else guess_default_camera(names))
        self.cb_cam.blockSignals(False)
        self._fill_resolutions()
        self.open_camera()

    def on_camera_changed(self, idx):
        if 0 <= idx < len(self.cam_names):
            self._fill_resolutions()
            self.open_camera()

    def _fill_resolutions(self):
        name = self.cam_names[self.cb_cam.currentIndex()]
        res = list_resolutions(name)
        saved = tuple(self.cfg.get("resolutions", {}).get(name, ()))
        self.cb_res.blockSignals(True)
        self.cb_res.clear()
        for w, h in res:
            self.cb_res.addItem(f"{w} × {h}", (w, h))
        self.cb_res.setCurrentIndex(res.index(saved) if saved in res else 0)
        self.cb_res.blockSignals(False)

    def open_camera(self):
        i = self.cb_cam.currentIndex()
        if not 0 <= i < len(self.cam_names):
            return
        name = self.cam_names[i]
        w, h = self.cb_res.currentData() or FALLBACK_RES[0]
        key = (i, name, w, h)
        if key == self.open_key:
            return
        self.open_key = key
        self.cam_size = None
        self.requested_size = (w, h)
        self.cfg.setdefault("resolutions", {})[name] = [w, h]
        self.cfg["camera"] = name
        self.set_frozen(False)
        self.viewer.measures.clear()
        self.viewer.clear_image(f"Łączenie z kamerą „{name}” ({w}×{h})…")
        self.lbl_fps.setText("")
        self.lbl_res.setText("")
        self.worker.send("open", i, w, h)

    def on_opened(self, w, h):
        self.cam_size = (w, h)
        self.lbl_res.setText(f"{w}×{h}")
        if self.requested_size and self.requested_size != (w, h):
            self.statusBar().showMessage(f"Kamera nie obsługuje {self.requested_size[0]}×{self.requested_size[1]}"
                                         f" - używam {w}×{h}.", 6000)
        self._apply_calibration()

    def on_failed(self, msg):
        self.cam_size = None
        self.open_key = None
        self.set_frozen(False)
        self.lbl_fps.setText("")
        self.viewer.clear_image(msg + "\n\nWybierz kamerę z listy albo kliknij ⟳ (odśwież) w panelu „Kamera”.")

    def on_frame(self):
        with self.worker.lock:
            item = self.worker.latest
            self.worker.pending = False
        if item is None or self.cam_size is None:
            return
        img, sharp = item
        self.viewer.set_image(img)
        now = time.time()
        self.sharp_hist.append((now, sharp))
        while self.sharp_hist and now - self.sharp_hist[0][0] > 8:
            self.sharp_hist.popleft()
        if now - self.last_sharp_ui > 0.2:
            self.last_sharp_ui = now
            peak = max(v for _, v in self.sharp_hist) or 1.0
            self.bar_sharp.setValue(int(100 * sharp / peak))

    # ------------------------------------------------------------------ parametry obrazu
    def set_param(self, key, value):
        if self.params.get(key) == value:
            return
        self.params[key] = value
        self.worker.params = dict(self.params)
        self.worker.version += 1
        if key in ("rot90", "flip_h", "flip_v", "angle"):
            self.viewer.clear_measures()
            self._update_orient_label()

    def rotate90(self, direction):
        # przy pojedynczym odbiciu obrót przed odbiciem działa w przeciwną stronę
        if self.params["flip_h"] != self.params["flip_v"]:
            direction = -direction
        self.set_param("rot90", (self.params["rot90"] + direction) % 4)

    def on_angle(self, val):
        self.sl_angle.blockSignals(True)
        self.sl_angle.setValue(round(val * 2))
        self.sl_angle.blockSignals(False)
        self.set_param("angle", float(val))

    def nudge_angle(self, d):
        val = self.sp_angle.value() + d
        if val > 180:
            val -= 360
        elif val < -180:
            val += 360
        self.sp_angle.setValue(val)

    def eventFilter(self, obj, ev):
        if obj is self.sl_angle and ev.type() == QtCore.QEvent.Type.MouseButtonDblClick:
            self.sp_angle.setValue(0)
            return True
        return super().eventFilter(obj, ev)

    def reset_orientation(self):
        for key in ("rot90", "flip_h", "flip_v", "angle"):
            self.set_param(key, DEFAULT_PARAMS[key])
        self._sync_widgets()

    def reset_adjustments(self):
        for key in ("brightness", "contrast", "gamma", "saturation", "sharpen", "avg", "clahe", "gray", "invert"):
            self.set_param(key, DEFAULT_PARAMS[key])
        self.set_param("wb", [1.0, 1.0, 1.0])
        self._sync_widgets()

    def _update_orient_label(self):
        text = f"Obrót {self.params['rot90'] * 90}°"
        if abs(self.params["angle"]) > 0.01:
            text += f" {self.params['angle']:+.1f}°"
        flips = [n for n, k in (("poziome", "flip_h"), ("pionowe", "flip_v")) if self.params[k]]
        if flips:
            text += ", odbicie " + " i ".join(flips)
        self.lbl_orient.setText(text)

    def set_frozen(self, frozen):
        frozen = bool(frozen) and self.cam_size is not None
        self.a_freeze.setChecked(frozen)
        self.worker.frozen = frozen
        self.worker.version += 1
        self.viewer.frozen = frozen
        self.viewer.update()

    # ------------------------------------------------------------------ narzędzia
    def set_tool(self, tool):
        self.viewer.set_tool(tool)
        for a, name in ((self.a_pan, "pan"), (self.a_line, "line"), (self.a_circle, "circle")):
            a.setChecked(name == tool)
        self.viewer.hint = {
            "calib": "KALIBRACJA: przeciągnij linię wzdłuż znanego odcinka   (Esc - anuluj)",
            "wb": "BALANS BIELI: kliknij biały lub szary obszar   (Esc - anuluj)",
        }.get(tool, "")
        self.viewer.update()

    def on_escape(self):
        if self.isFullScreen():
            self.toggle_fullscreen()
        self.set_tool("pan")

    def set_overlay(self, key, value):
        self.viewer.ov[key] = bool(value)
        self.viewer.update()
        if key in ("scalebar", "grid") and value and not self.viewer.ppmm:
            self.statusBar().showMessage("Wskazówka: po kalibracji skali siatka i podziałka są w mm/µm.", 5000)

    def start_wb(self):
        if self.viewer.img is None:
            return
        self.set_tool("wb")

    def on_wb_point(self, x, y):
        self.set_tool("pan")
        img = self.viewer.img
        if img is None:
            return
        xi, yi = int(x), int(y)
        r = g = b = n = 0
        for yy in range(max(0, yi - 4), min(img.height(), yi + 5)):
            for xx in range(max(0, xi - 4), min(img.width(), xi + 5)):
                c = img.pixelColor(xx, yy)
                r, g, b, n = r + c.red(), g + c.green(), b + c.blue(), n + 1
        if not n:
            return
        r, g, b = r / n, g / n, b / n
        if min(r, g, b) < 8:
            self.statusBar().showMessage("Wybrany obszar jest za ciemny - kliknij jaśniejszy, biały/szary fragment.", 6000)
            return
        mean = (r + g + b) / 3
        wb = self.params["wb"]
        new = [min(4.0, max(0.25, wb[0] * mean / b)),
               min(4.0, max(0.25, wb[1] * mean / g)),
               min(4.0, max(0.25, wb[2] * mean / r))]
        self.set_param("wb", new)
        self.statusBar().showMessage("Ustawiono balans bieli (możesz kliknąć jeszcze raz, by doprecyzować).", 5000)

    # ------------------------------------------------------------------ kalibracja
    def _fill_calib_combo(self, select=None):
        self.cb_cal.blockSignals(True)
        self.cb_cal.clear()
        self.cb_cal.addItem("brak (wymiary w pikselach)", None)
        for name in sorted(self.calibs, key=str.lower):
            self.cb_cal.addItem(name, name)
        idx = self.cb_cal.findData(select) if select else 0
        self.cb_cal.setCurrentIndex(max(0, idx))
        self.cb_cal.blockSignals(False)
        self._apply_calibration()

    def on_calibration_changed(self, _):
        self.cfg["calibration"] = self.cb_cal.currentData()
        self._apply_calibration()

    def _apply_calibration(self):
        name = self.cb_cal.currentData()
        c = self.calibs.get(name) if name else None
        if not c:
            self.viewer.ppmm = None
            self.lbl_cal.setText("Bez kalibracji pomiary są w pikselach.")
        else:
            ppmm = c["ppmm"]
            note = ""
            if self.cam_size and self.cam_size[0] != c["w"]:
                ppmm *= self.cam_size[0] / c["w"]
                note = f"\n(przeliczona z {c['w']}×{c['h']} - dla pewności skalibruj ponownie)"
            self.viewer.ppmm = ppmm
            self.lbl_cal.setText(f"1 mm = {ppmm:.1f} px,  1 px = {1000 / ppmm:.2f} µm{note}")
        self.viewer.update()

    def start_calibration(self):
        if self.viewer.img is None:
            return
        self.set_tool("calib")

    def on_calib_line(self, px):
        self.set_tool("pan")
        dlg = CalibDialog(self, px, sorted(self.calibs, key=str.lower), self.cb_cal.currentData())
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        name, mm = dlg.values()
        if not name or mm <= 0:
            return
        w, h = self.cam_size or (self.viewer.img.width(), self.viewer.img.height())
        self.calibs[name] = {"ppmm": px / mm, "w": w, "h": h}
        self._fill_calib_combo(name)
        self.cfg["calibration"] = name
        self.save_settings()
        self.statusBar().showMessage(f"Zapisano kalibrację „{name}”.", 5000)

    def delete_calibration(self):
        name = self.cb_cal.currentData()
        if not name:
            return
        ans = QtWidgets.QMessageBox.question(self, APP_NAME, f"Usunąć profil kalibracji „{name}”?")
        if ans == QtWidgets.QMessageBox.StandardButton.Yes:
            self.calibs.pop(name, None)
            self._fill_calib_combo(None)
            self.save_settings()

    # ------------------------------------------------------------------ zapis
    def _ensure_dir(self):
        try:
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)
            return self.save_dir
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Nie można utworzyć folderu:\n{self.save_dir}\n\n{e}")
            return None

    def export_image(self, with_overlays):
        img = self.viewer.img
        if img is None:
            return None
        out = img.copy()
        if with_overlays:
            p = QtGui.QPainter(out)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            k = max(1.0, out.width() / 1100)
            paint_overlays(p, out.width(), out.height(), 1.0, 0.0, 0.0, QRectF(0, 0, out.width(), out.height()),
                           k, self.viewer.ov, self.viewer.measures, self.viewer.ppmm)
            p.end()
        return out

    def take_snapshot(self):
        out = self.export_image(self.chk_export_ov.isChecked())
        if out is None:
            self.statusBar().showMessage("Brak obrazu do zapisania.", 4000)
            return
        folder = self._ensure_dir()
        if folder is None:
            return
        jpg = self.cb_fmt.currentIndex() == 1
        path = unique_path(folder, f"Mikroskop_{stamp()}", ".jpg" if jpg else ".png")
        if out.save(str(path), "JPG" if jpg else "PNG", 95 if jpg else -1):
            self.viewer.do_flash()
            self.statusBar().showMessage(f"Zapisano zdjęcie: {path}", 6000)
        else:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Nie udało się zapisać:\n{path}")

    def copy_image(self):
        out = self.export_image(self.chk_export_ov.isChecked())
        if out is not None:
            QtWidgets.QApplication.clipboard().setImage(out)
            self.statusBar().showMessage("Skopiowano obraz do schowka.", 3000)

    def toggle_recording(self, _checked=None):
        self.a_rec.setChecked(self.rec_t0 is not None)
        if self.rec_pending:
            return
        if self.rec_t0 is None:
            if self.viewer.img is None:
                self.statusBar().showMessage("Brak obrazu do nagrania.", 4000)
                return
            folder = self._ensure_dir()
            if folder is None:
                return
            self.rec_pending = True
            self.a_rec.setText("⏳ Start…")
            self.worker.send("rec_start", str(unique_path(folder, f"Mikroskop_{stamp()}", ".mp4")))
        else:
            self.rec_pending = True
            self.worker.send("rec_stop")

    def on_recording(self, active, info):
        self.rec_pending = False
        if active:
            self.rec_t0 = time.time()
            self.a_rec.setChecked(True)
            self.a_rec.setText("⏹ Zatrzymaj")
            self.rec_timer.start()
            self._tick_rec()
            self.statusBar().showMessage(f"Nagrywanie: {info}", 4000)
            return
        was_recording = self.rec_t0 is not None
        self.rec_t0 = None
        self.rec_timer.stop()
        self.a_rec.setChecked(False)
        self.a_rec.setText("⏺ Nagrywaj")
        self.lbl_rec.setText("")
        self.viewer.rec_text = ""
        self.viewer.update()
        if was_recording:
            self.statusBar().showMessage(f"Zapisano wideo: {info}", 8000)
        else:
            QtWidgets.QMessageBox.warning(self, APP_NAME, info)

    def _tick_rec(self):
        if self.rec_t0 is None:
            return
        t = int(time.time() - self.rec_t0)
        text = f"● REC {t // 60:02d}:{t % 60:02d}"
        self.lbl_rec.setText(text)
        self.viewer.rec_text = text
        self.viewer.update()

    def choose_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder na zdjęcia i filmy", self.save_dir)
        if d:
            self.save_dir = d
            self._update_dir_label()

    def open_dir(self):
        folder = self._ensure_dir()
        if folder:
            os.startfile(folder)

    def _update_dir_label(self):
        self.lbl_dir.setText(f"Folder: {self.save_dir}")

    def choose_color(self):
        c = QtWidgets.QColorDialog.getColor(self.viewer.ov["color"], self, "Kolor nakładek")
        if c.isValid():
            self.viewer.ov["color"] = c
            self._update_color_btn()
            self.viewer.update()

    def _update_color_btn(self):
        c = self.viewer.ov["color"]
        self.btn_color.setStyleSheet(f"background-color: {c.name()}; min-height: 20px;")

    # ------------------------------------------------------------------ okno
    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized() if self.was_maximized else self.showNormal()
        else:
            self.was_maximized = self.isMaximized()
            self.showFullScreen()

    def show_help(self):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(f"{APP_NAME} - pomoc")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(HELP_TEXT)
        box.exec()

    def save_settings(self):
        cfg = dict(self.cfg)
        cfg.update({
            "params": self.params,
            "overlay": {"cross": self.viewer.ov["cross"], "grid": self.viewer.ov["grid"],
                        "scalebar": self.viewer.ov["scalebar"], "color": self.viewer.ov["color"].name()},
            "save_dir": self.save_dir,
            "img_format": "jpg" if self.cb_fmt.currentIndex() == 1 else "png",
            "export_overlays": self.chk_export_ov.isChecked(),
            "calibrations": self.calibs,
            "calibration": self.cb_cal.currentData(),
        })
        if not self.isFullScreen():
            cfg["geometry"] = bytes(self.saveGeometry().toBase64()).decode()
            cfg["state"] = bytes(self.saveState().toBase64()).decode()
        try:
            SETTINGS_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            log(f"Zapis ustawień: {e!r}")

    def closeEvent(self, e):
        if self.isFullScreen():
            self.showNormal()
        self.save_settings()
        self.worker.stop()
        e.accept()


# --------------------------------------------------------------------------- start

def app_icon():
    if ICON_FILE.exists():
        return QtGui.QIcon(str(ICON_FILE))
    pm = QtGui.QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    f = QtGui.QFont("Segoe UI Emoji")
    f.setPixelSize(50)
    p.setFont(f)
    p.drawText(QRectF(pm.rect()), ALIGN_CENTER, "🔬")
    p.end()
    return QtGui.QIcon(pm)


def apply_dark_theme(app):
    app.setStyle("Fusion")
    C, R, G = QtGui.QColor, QtGui.QPalette.ColorRole, QtGui.QPalette.ColorGroup
    pal = QtGui.QPalette()
    for role, color in ((R.Window, C(37, 37, 40)), (R.WindowText, C(225, 225, 225)),
                        (R.Base, C(26, 26, 28)), (R.AlternateBase, C(45, 45, 48)),
                        (R.ToolTipBase, C(50, 50, 54)), (R.ToolTipText, C(230, 230, 230)),
                        (R.Text, C(225, 225, 225)), (R.Button, C(50, 50, 54)),
                        (R.ButtonText, C(225, 225, 225)), (R.BrightText, C(255, 80, 80)),
                        (R.Highlight, C(0, 120, 215)), (R.HighlightedText, C(255, 255, 255)),
                        (R.Link, C(90, 160, 255)), (R.PlaceholderText, C(130, 130, 130))):
        pal.setColor(role, color)
    for role in (R.Text, R.ButtonText, R.WindowText):
        pal.setColor(G.Disabled, role, C(120, 120, 120))
    app.setPalette(pal)
    app.setStyleSheet("""
        QToolButton:checked { background: #0b4f8a; border: 1px solid #3d85c6; border-radius: 3px; }
        QGroupBox { margin-top: 14px; border: 1px solid #44444a; border-radius: 5px; padding-top: 4px; }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #8ab4f8; }
        QToolBar { spacing: 2px; }
    """)


def excepthook(etype, value, tb):
    text = "".join(traceback.format_exception(etype, value, tb))
    log(text)
    if QtWidgets.QApplication.instance():
        QtWidgets.QMessageBox.critical(None, APP_NAME, f"Wystąpił błąd:\n\n{value}\n\nSzczegóły w pliku {LOG_FILE.name}.")


def main():
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MikroskopUSB.App")
    except (AttributeError, OSError):
        pass
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    apply_dark_theme(app)
    sys.excepthook = excepthook
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
