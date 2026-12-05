"""
NEXUSTEKFUSION - UNIFIED WEIGHING + VISION INSPECTION
=====================================================
- ESP32 + 4 x HX711 digital weighing (serial 115200)
- Live YOLO object detection with MANUAL ROI (inspection mode)
- PER-ZONE INVENTORY: draw up to 4 zones, each with its own class,
  item name, and INDEPENDENT CONFIDENCE SLIDER.
  QUANTITY IS COUNTED PURELY FROM CAMERA DETECTIONS (no unit weight).
- Baseline snapshot -> flags any new / interchanged item in the ROI
- Automatic Inventory Quantity Calculation + Low-stock email alerts
- FIXED USB camera integration (backend fallback + warm-up + no double-open)
- CSV LEDGER: persistent stock across restarts + downloadable on demand
- ALL TABS SCROLLABLE (mouse wheel + scrollbar)
- UNIT-WEIGHT CALIBRATION FROM SAMPLE + LIVE DELTA TRACKING
- IMPROVED LOAD CELL: adaptive filtering, fast step response, quick settle
- FIXED VISION LABELS: class-name normalization, per-class colors,
  inference throttling (no more stale labels), class-conflict resolver
- NEW: TWO CAMERAS side by side (Cam 1 -> boxes 1-2, Cam 2 -> boxes 3-4), each with its own
       ROI/baseline + zones; same wrong-item / wrong-size logic on both
- NEW: WRONG-ITEM (class) + WRONG-SIZE warnings per zone (red box, banner, beep, e-mail)
- NEW: 4-zone inventory with per-zone confidence + vision-only quantity
       + report CSV export (no weights)

Requires: ultralytics, opencv-python, pillow, pyserial
Model file: 'best (4).pt' in the same folder.

NOTE: This file imports from csv_ledger.py — keep both in the same folder.
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, filedialog
import threading, queue, time, re, json, os, sys, csv
from collections import defaultdict, deque
from datetime import datetime

# ---------- CSV ledger module (separate file) ----------
from csv_ledger import CsvLedger

# ---------- optional deps ----------
try:
    import cv2, numpy as np
    HAS_CV = True
except Exception:
    HAS_CV = False
try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except Exception:
    HAS_PIL = False
try:
    import serial, serial.tools.list_ports
    HAS_SERIAL = True
except Exception:
    HAS_SERIAL = False
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except Exception:
    HAS_YOLO = False
try:
    import smtplib, ssl
    from email.message import EmailMessage
    HAS_EMAIL = True
except Exception:
    HAS_EMAIL = False


# ---------- constants ----------
APP_TITLE = "NEXUSTEKFUSION | Weighing + Vision Inspection"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(SCRIPT_DIR, "nexustekfusion_config.json")
CSV_FILE = os.path.join(SCRIPT_DIR, "nexustekfusion_inventory.csv")
ZONE_REPORT_DIR = os.path.join(SCRIPT_DIR, "inventory_reports")
os.makedirs(ZONE_REPORT_DIR, exist_ok=True)

# >>> Model is hard-coded (no file picker) <<<
DEFAULT_MODEL = os.path.join(SCRIPT_DIR, "best (4).pt")

DEFAULT_THRESHOLD = 5.0
DEFAULT_LOW_STOCK = 10
RX_POLL_MS = 80
CAM_POLL_MS = 15

# ---- live-delta tuning ----
SETTLE_SECONDS = 0.35
SETTLE_EPS_G   = 0.05

# ---- vision tuning ----
INFER_EVERY_N_FRAMES = 3
CLASS_CONFLICT_IOU   = 0.60
MAX_ZONES            = 4      # total (2 per camera)
MAX_ZONES_PER_CAM    = 2
NUM_CAMERAS          = 2

# ---- wrong-item / wrong-size warning tuning ----
MISMATCH_STREAK      = 3      # consecutive inference cycles before alarm fires
DEFAULT_SIZE_TOL     = 25     # % tolerance on learned size
DEFAULT_MISMATCH_CONF = 35    # % min confidence for a foreign item to count
CONTAINED_FRAC       = 0.60   # foreign box this inside a primary box = part of it
ALERT_COOLDOWN_S     = 60     # min seconds between mismatch e-mails (per zone)

# Per-class BGR colours (first 4 classes)
CLASS_COLORS_BGR = [
    (0, 165, 255),    # orange
    (30, 220, 255),   # yellow
    (255, 144, 30),   # blue
    (255, 0, 128),    # purple
]

# Zone rectangle colours (each zone a different colour, cycling)
ZONE_COLORS_BGR = [
    (0, 255, 0),      # green
    (255, 180, 0),    # cyan-blue
    (255, 0, 255),    # magenta
    (0, 255, 255),    # yellow
]


# =====================================================================
# IMPROVED WEIGHT FILTER  (unchanged)
# =====================================================================
class FastWeightFilter:

    def __init__(self, target_hz=10.0):
        self.target_hz   = target_hz
        self._buf        = deque(maxlen=3)
        self._ema        = None
        self._stable_cnt = 0
        self._last_out   = 0.0
        self._settle_win = deque(maxlen=int(target_hz * 0.5))
        self._progress   = 0
        self.alpha_fast  = 0.85
        self.alpha_slow  = 0.20
        self.step_thresh = 8.0
        self.settle_band = 1.0
        self.settle_need = 3

    def reset(self, value=None):
        self._buf.clear()
        self._ema        = value
        self._stable_cnt = 0
        self._last_out   = value if value is not None else 0.0
        self._settle_win.clear()
        self._progress   = 0

    def update(self, raw):
        self._buf.append(raw)
        med = sorted(self._buf)[len(self._buf) // 2]

        if self._ema is None:
            self._ema = med
            self._last_out = med
            return med, False, 0

        delta = med - self._ema
        adelta = abs(delta)

        if adelta > self.step_thresh:
            self._ema = med
            self._stable_cnt = 0
            self._settle_win.clear()
            self._progress = 0
        else:
            if adelta > self.settle_band:
                alpha = self.alpha_fast
            else:
                alpha = self.alpha_slow
            self._ema = self._ema + alpha * (med - self._ema)

        out = self._ema

        self._settle_win.append(out)
        if len(self._settle_win) >= self._settle_win.maxlen:
            spread = max(self._settle_win) - min(self._settle_win)
            if spread <= self.settle_band:
                self._stable_cnt += 1
                if self._stable_cnt >= self.settle_need:
                    self._progress = 100
                else:
                    self._progress = min(99, int(100 * self._stable_cnt / self.settle_need))
            else:
                self._stable_cnt = 0
                self._progress = max(0, 100 - int(100 * min(1.0, spread / (self.settle_band * 4))))

        stable = self._progress >= 100
        self._last_out = out
        return out, stable, self._progress


# =====================================================================
# Vision helpers
# =====================================================================
def _normalize_class_names(names):
    out = {}
    if isinstance(names, dict):
        for k, v in names.items():
            try:
                out[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
    elif isinstance(names, (list, tuple)):
        for k, v in enumerate(names):
            out[int(k)] = str(v)
    return out


def _color_for_class(cid):
    if 0 <= cid < len(CLASS_COLORS_BGR):
        return CLASS_COLORS_BGR[cid]
    h = (cid * 2654435761) & 0xFFFFFF
    return ((h >> 16) & 255, (h >> 8) & 255, h & 255)


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _resolve_class_conflicts(detections, iou_thresh=CLASS_CONFLICT_IOU):
    if not detections:
        return detections
    ordered = sorted(detections, key=lambda d: d["conf"], reverse=True)
    kept = []
    for d in ordered:
        conflict = False
        for k in kept:
            if d["class_id"] == k["class_id"]:
                continue
            if _iou(d["box"], k["box"]) >= iou_thresh:
                conflict = True
                break
        if not conflict:
            kept.append(d)
    return kept


def _rectangles_overlap(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


def _contained_fraction(inner, outer):
    """Fraction of `inner` box area that lies inside `outer` box."""
    ix1 = max(inner[0], outer[0]); iy1 = max(inner[1], outer[1])
    ix2 = min(inner[2], outer[2]); iy2 = min(inner[3], outer[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def _short_long(box):
    w = max(1, box[2] - box[0]); h = max(1, box[3] - box[1])
    return (min(w, h), max(w, h))


def _analyze_zone(zone, dets, mismatch_conf):
    """
    Returns (quantity, issues, primary_boxes) for one zone.
      quantity : correct-class detections (>= zone confidence) whose centre is in the zone
      issues   : list of {"box","kind","text"} for
                   - kind "CLASS": a different class sitting in this box (nut in bolt box)
                   - kind "SIZE" : right class but size differs from the learned reference
                                   (short bolt among long bolts, small nut among big nuts)
    """
    zx1, zy1, zx2, zy2 = zone["rect"]
    zname = zone["name"]
    zcid = zone["class_id"]
    in_zone = []
    for d in dets:
        cx = (d["box"][0] + d["box"][2]) / 2
        cy = (d["box"][1] + d["box"][3]) / 2
        if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
            in_zone.append(d)

    primary = [d for d in in_zone
               if d["class_id"] == zcid and d["conf"] >= zone["confidence"]]
    issues = []

    for d in in_zone:
        if d["class_id"] == zcid or d["conf"] < mismatch_conf:
            continue
        cname = str(d["class_name"]).lower()
        # a bolt's own head is not a foreign item inside a bolt box
        if "head" in cname and "bolt" in str(zone.get("class_name", "")).lower():
            continue
        # a nut threaded ON a bolt / head drawn on a bolt = part of that item
        if any(_contained_fraction(d["box"], p["box"]) >= CONTAINED_FRAC for p in primary):
            continue
        issues.append({"box": d["box"], "kind": "CLASS",
                       "text": f"WRONG ITEM: {d['class_name']} in {zname}"})

    ref = zone.get("ref_size")
    if ref:
        tol = zone.get("size_tol", DEFAULT_SIZE_TOL) / 100.0
        for p in primary:
            sh, lg = _short_long(p["box"])
            if abs(lg / ref["long"] - 1) > tol or abs(sh / ref["short"] - 1) > tol:
                issues.append({"box": p["box"], "kind": "SIZE",
                               "text": f"WRONG SIZE in {zname}"})
    return len(primary), issues, [p["box"] for p in primary]


class CamChannel:
    """All state that belongs to ONE camera (thread, canvas, ROI, zones...)."""

    def __init__(self, cid, title, default_index, zone_offset):
        self.cid = cid
        self.title = title
        self.zone_offset = zone_offset          # box numbering: cam1 -> 1,2 ; cam2 -> 3,4
        self.index_var = tk.IntVar(value=default_index)
        self.running = False
        self.thread = None
        self.queue = queue.Queue(maxsize=2)
        self.canvas = None
        self.image_item = None
        self.photo = None
        self.frame_size = (1280, 720)
        self.disp_scale = 1.0
        self.disp_off_x = 0
        self.disp_off_y = 0
        self.drag_start = None
        self.preview_item = None
        # inspection
        self.roi = None
        self.baseline_counts = None
        self.det_lock = threading.Lock()
        self.current_counts = {}
        self.current_detections = []
        self._last_change_signature = None
        self._frame_counter = 0
        # zones
        self.zones = []
        self.zones_lock = threading.Lock()
        # tk vars / widgets
        self.roi_info_var = tk.StringVar(value="ROI: not set")
        self.banner_var = tk.StringVar(value="Draw a box on the camera to begin inspection")
        self.counts_var = tk.StringVar(value="")
        self.zone_summary_var = tk.StringVar(value="No zones configured")
        self.cam_button = None
        self.banner = None
        self.inspection_toolbar = None
        self.zone_rows_frame = None


# =====================================================================
# MAIN APPLICATION
# =====================================================================
class UnifiedApp:

    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.state("zoomed")
        self.root.minsize(1000, 600)

        # -------- weighing / serial --------
        self.ser = None
        self.reader_active = False
        self.rx = queue.Queue()
        self.weights = [0.0] * 4
        self.stable = [False] * 4
        self.progress = [0] * 4
        self.total_weights = [0.0] * 4
        self.total_quantities = [0] * 4
        self.low_stock_thresholds = [DEFAULT_LOW_STOCK] * 4
        self.alert_active = [False] * 4
        self.pending_calibration = None
        self._last_total_s = None

        self.filters = [FastWeightFilter(target_hz=10.0) for _ in range(4)]

        # -------- live delta tracking --------
        self.reference_weight = [0.0] * 4
        self.reference_qty    = [0] * 4
        self._last_settle     = [0.0] * 4
        self._last_stable_wt  = [0.0] * 4
        self._pending_delta   = [None] * 4
        self.auto_commit_var  = tk.BooleanVar(value=False)
        self.delta_banner_vars = [tk.StringVar(value="") for _ in range(4)]

        # -------- vision (two independent camera channels) --------
        self.channels = [
            CamChannel(0, "CAMERA 1  (Boxes 1-2)", 1, 0),
            CamChannel(1, "CAMERA 2  (Boxes 3-4)", 2, MAX_ZONES_PER_CAM),
        ]
        self.model = None
        self.model_lock = threading.Lock()      # one YOLO model shared by both camera threads
        self.class_names = {}
        self.zone_mode_var = tk.StringVar(value="inspection")
        self.zone_total_qty_var = tk.StringVar(value="0 pcs")

        # -------- email config --------
        self.email_cfg = {
            "enabled": False, "smtp_host": "smtp.gmail.com", "smtp_port": "587",
            "use_tls": True, "username": "", "password": "",
            "from_addr": "", "to_addrs": "",
        }

        self.ledger = CsvLedger(
            CSV_FILE, n_machines=4,
            log_fn=lambda msg: self._safe_log(msg),
        )

        # -------- StringVars --------
        self.port = tk.StringVar()
        self.connection = tk.StringVar(value="DISCONNECTED")
        self.status = tk.StringVar(value="Ready")
        self.total_var = tk.StringVar(value="0.000 kg")
        self.grand_weight_var = tk.StringVar(value="0.000 kg")
        self.grand_quantity_var = tk.StringVar(value="0 items")
        self.alert_banner_var = tk.StringVar(value="✓ All stock levels OK")
        self.weight_vars = [tk.StringVar(value="0.000 kg") for _ in range(4)]
        self.state_vars = [tk.StringVar(value="ZERO / EMPTY") for _ in range(4)]
        self.reference_vars = [tk.StringVar(value="1") for _ in range(4)]
        self.threshold_vars = [tk.StringVar(value=str(DEFAULT_THRESHOLD)) for _ in range(4)]
        self.item_vars = [tk.StringVar(value=f"Item {i+1}") for i in range(4)]
        self.unit_vars = [tk.StringVar(value="piece") for _ in range(4)]
        self.unit_weight_vars = [tk.StringVar(value="") for _ in range(4)]
        self.quantity_vars = [tk.StringVar(value="0") for _ in range(4)]
        self.low_stock_vars = [tk.StringVar(value=str(DEFAULT_LOW_STOCK)) for _ in range(4)]

        self.conf_var = tk.IntVar(value=40)
        self.iou_var = tk.IntVar(value=45)
        self.mismatch_conf_var = tk.IntVar(value=DEFAULT_MISMATCH_CONF)
        self.model_status_var = tk.StringVar(value="Model: not loaded")

        self.email_enabled_var = tk.BooleanVar(value=False)
        self.email_host_var = tk.StringVar(value="smtp.gmail.com")
        self.email_port_var = tk.StringVar(value="587")
        self.email_tls_var = tk.BooleanVar(value=True)
        self.email_user_var = tk.StringVar(value="")
        self.email_pass_var = tk.StringVar(value="")
        self.email_from_var = tk.StringVar(value="")
        self.email_to_var = tk.StringVar(value="")

        self.load_config()
        self._load_totals_from_csv()
        self.build_ui()
        self.refresh_ports()

        if HAS_YOLO:
            self.root.after(150, self.load_model_async)

        self.root.after(RX_POLL_MS, self.process_rx)
        self.root.after(CAM_POLL_MS, self.poll_camera_frame)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    # =================================================================
    def _safe_log(self, msg):
        try:
            if getattr(self, "alert_log", None) is not None:
                self.log_alert(msg)
            else:
                print(msg)
        except Exception:
            print(msg)

    # =================================================================
    # SCROLLABLE TAB HELPER
    # =================================================================
    def make_scrollable(self, parent):
        outer = ttk.Frame(parent)
        outer.pack(fill="both", expand=True)
        canvas = tk.Canvas(outer, highlightthickness=0, borderwidth=0)
        vbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vbar.set)
        vbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_canvas_configure(event):
            canvas.itemconfigure(window_id, width=event.width)
        canvas.bind("<Configure>", _on_canvas_configure)

        def _on_inner_configure(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
        inner.bind("<Configure>", _on_inner_configure)

        def _on_mousewheel(event):
            delta = 0
            if event.num == 4:
                delta = -1
            elif event.num == 5:
                delta = 1
            elif event.delta:
                delta = -1 if event.delta > 0 else 1
            canvas.yview_scroll(delta, "units")

        def _bind_wheel(_):
            canvas.bind_all("<MouseWheel>", _on_mousewheel)
            canvas.bind_all("<Button-4>", _on_mousewheel)
            canvas.bind_all("<Button-5>", _on_mousewheel)

        def _unbind_wheel(_):
            canvas.unbind_all("<MouseWheel>")
            canvas.unbind_all("<Button-4>")
            canvas.unbind_all("<Button-5>")

        canvas.bind("<Enter>", _bind_wheel)
        canvas.bind("<Leave>", _unbind_wheel)
        return inner

    # =================================================================
    # CONFIG
    # =================================================================
    def load_config(self):
        if not os.path.exists(CONFIG_FILE):
            return
        try:
            with open(CONFIG_FILE, "r") as f:
                data = json.load(f)
            machines = data.get("machines", [])
            for i in range(min(4, len(machines))):
                m = machines[i]
                self.item_vars[i].set(m.get("item", f"Item {i+1}"))
                self.unit_vars[i].set(m.get("unit", "piece"))
                self.unit_weight_vars[i].set(str(m.get("unit_weight", "")))
                self.threshold_vars[i].set(str(m.get("threshold", DEFAULT_THRESHOLD)))
                low = int(m.get("low_stock_threshold", DEFAULT_LOW_STOCK))
                self.low_stock_vars[i].set(str(low))
                self.low_stock_thresholds[i] = low
                self.total_weights[i] = float(m.get("total_weight", 0.0))
                self.total_quantities[i] = int(m.get("total_quantity", 0))
                self.reference_weight[i] = float(m.get("reference_weight", 0.0))
                self.reference_qty[i]    = int(m.get("reference_qty", 0))
            em = data.get("email", {})
            self.email_cfg.update(em)
            self.email_enabled_var.set(self.email_cfg.get("enabled", False))
            self.email_host_var.set(self.email_cfg.get("smtp_host", "smtp.gmail.com"))
            self.email_port_var.set(str(self.email_cfg.get("smtp_port", "587")))
            self.email_tls_var.set(self.email_cfg.get("use_tls", True))
            self.email_user_var.set(self.email_cfg.get("username", ""))
            self.email_pass_var.set(self.email_cfg.get("password", ""))
            self.email_from_var.set(self.email_cfg.get("from_addr", ""))
            self.email_to_var.set(self.email_cfg.get("to_addrs", ""))
            cam_idxs = data.get("camera_indices")
            if cam_idxs is None and data.get("camera_index") is not None:
                cam_idxs = [int(data["camera_index"]), int(data["camera_index"]) + 1]
            if cam_idxs:
                for ch, v in zip(self.channels, cam_idxs):
                    ch.index_var.set(int(v))
        except Exception as e:
            print("Config loading:", e)

    def save_config(self):
        data = {"machines": [], "email": {},
                "camera_indices": [c.index_var.get() for c in self.channels]}
        for i in range(4):
            try:
                threshold = max(0, float(self.threshold_vars[i].get()))
            except ValueError:
                threshold = DEFAULT_THRESHOLD
            try:
                uw = float(self.unit_weight_vars[i].get())
                if uw <= 0:
                    uw = ""
            except ValueError:
                uw = ""
            try:
                low = max(0, int(self.low_stock_vars[i].get()))
            except ValueError:
                low = DEFAULT_LOW_STOCK
            data["machines"].append({
                "item": self.item_vars[i].get(),
                "unit": self.unit_vars[i].get(),
                "unit_weight": uw,
                "threshold": threshold,
                "total_weight": self.total_weights[i],
                "total_quantity": self.total_quantities[i],
                "low_stock_threshold": low,
                "reference_weight": self.reference_weight[i],
                "reference_qty": self.reference_qty[i],
            })
            self.low_stock_thresholds[i] = low
        data["email"] = {
            "enabled": self.email_enabled_var.get(),
            "smtp_host": self.email_host_var.get(),
            "smtp_port": self.email_port_var.get(),
            "use_tls": self.email_tls_var.get(),
            "username": self.email_user_var.get(),
            "password": self.email_pass_var.get(),
            "from_addr": self.email_from_var.get(),
            "to_addrs": self.email_to_var.get(),
        }
        self.email_cfg = data["email"]
        try:
            with open(CONFIG_FILE, "w") as f:
                json.dump(data, f, indent=4)
            return True
        except Exception as e:
            messagebox.showerror("Save error", str(e))
            return False

    # =================================================================
    # CSV ledger wrappers
    # =================================================================
    def _load_totals_from_csv(self):
        totals_qty, totals_wt = self.ledger.load_totals()
        for i in range(4):
            self.total_quantities[i] = totals_qty[i]
            self.total_weights[i]    = totals_wt[i]
        print("Stock totals restored from CSV ledger.")

    def _append_csv(self, i, action, qty_change, weight_change):
        self.ledger.append(
            machine_index=i,
            item=self.item_vars[i].get(),
            unit=self.unit_vars[i].get(),
            action=action,
            qty_change=qty_change,
            weight_change=weight_change,
            unit_weight=self.unit_weight_vars[i].get() or "0",
            total_qty_after=self.total_quantities[i],
            total_weight_after=self.total_weights[i],
        )

    def download_csv(self):
        if not os.path.exists(CSV_FILE):
            messagebox.showinfo("Download CSV",
                                "No CSV file exists yet — add some stock first.")
            return
        dest = filedialog.asksaveasfilename(
            title="Save inventory CSV",
            defaultextension=".csv",
            initialfile=self.ledger.suggested_download_name(),
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialdir=os.path.expanduser("~"),
        )
        if not dest:
            return
        if self.ledger.copy_to(dest):
            self.log_alert(f"CSV downloaded to {dest}")
            messagebox.showinfo("Download CSV", f"Saved to:\n{dest}")
        else:
            messagebox.showerror("Download CSV", "Copy failed — see log.")

    # =================================================================
    # UI
    # =================================================================
    def build_ui(self):
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill="both", expand=True)

        header = ttk.Frame(main)
        header.pack(fill="x")
        ttk.Label(header, text="NEXUSTEKFUSION", font=("Segoe UI", 20, "bold")).pack(side="left")
        ttk.Label(header, text="  ·  SMART WEIGHING + VISION INSPECTION",
                  font=("Segoe UI", 11)).pack(side="left")

        conn = ttk.LabelFrame(main, text="CONNECTIONS", padding=6)
        conn.pack(fill="x", pady=6)

        ttk.Label(conn, text="ESP32 PORT:").pack(side="left")
        self.port_box = ttk.Combobox(conn, textvariable=self.port, width=12, state="readonly")
        self.port_box.pack(side="left", padx=4)
        ttk.Button(conn, text="REFRESH", command=self.refresh_ports).pack(side="left", padx=2)
        self.connect_button = ttk.Button(conn, text="CONNECT", command=self.toggle_connection)
        self.connect_button.pack(side="left", padx=6)
        ttk.Label(conn, textvariable=self.connection, font=("Segoe UI", 10, "bold")).pack(side="left", padx=6)
        if not HAS_SERIAL:
            ttk.Label(conn, text="(pyserial missing)", foreground="#b71c1c").pack(side="left")

        ttk.Separator(conn, orient="vertical").pack(side="left", fill="y", padx=10)

        self.cam_all_button = ttk.Button(conn, text="START BOTH CAMERAS",
                                         command=self.toggle_all_cameras)
        self.cam_all_button.pack(side="left", padx=6)
        ttk.Label(conn, textvariable=self.model_status_var, foreground="#0877c9").pack(side="left", padx=8)
        if not (HAS_CV and HAS_PIL and HAS_YOLO):
            ttk.Label(conn, text="(vision libs missing)", foreground="#b71c1c").pack(side="left")

        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill="both", expand=True, pady=6)

        self.ops_tab = ttk.Frame(self.tabs, padding=6)
        self.inventory_tab = ttk.Frame(self.tabs, padding=6)
        self.email_tab = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(self.ops_tab, text="LIVE OPERATIONS (Weighing + Vision)")
        self.tabs.add(self.inventory_tab, text="INVENTORY")
        self.tabs.add(self.email_tab, text="ALERTS & EMAIL")

        self.build_ops_tab()
        self.build_inventory_tab()
        self.build_email_tab()

        ttk.Label(main, textvariable=self.status, foreground="#0877c9",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=2)

        log_frame = ttk.LabelFrame(main, text="SYSTEM LOG", padding=4)
        log_frame.pack(fill="x", pady=4)
        self.log = tk.Text(log_frame, height=4, font=("Consolas", 9))
        self.log.pack(fill="x", expand=True)

    def build_ops_tab(self):
        tab = self.make_scrollable(self.ops_tab)
        tab.rowconfigure(0, weight=1)
        tab.columnconfigure(0, weight=5)
        tab.columnconfigure(1, weight=2)

        vision = ttk.LabelFrame(
            tab, text="VISION — two cameras side by side (drag on a video to draw ROI / zones)",
            padding=6)
        vision.grid(row=0, column=0, sticky="nsew", padx=(0, 4))

        mode_row = ttk.Frame(vision)
        mode_row.pack(fill="x", pady=(0, 4))
        ttk.Label(mode_row, text="MODE (both cameras):", font=("Segoe UI", 9, "bold")).pack(side="left")
        ttk.Radiobutton(mode_row, text="Inspection (ROI baseline diff)",
                        variable=self.zone_mode_var, value="inspection",
                        command=self._on_mode_change).pack(side="left", padx=4)
        ttk.Radiobutton(mode_row, text="Inventory zones (per-box confidence)",
                        variable=self.zone_mode_var, value="zones",
                        command=self._on_mode_change).pack(side="left", padx=4)

        cams = ttk.Frame(vision)
        cams.pack(fill="both", expand=True)
        cams.columnconfigure(0, weight=1, uniform="cam")
        cams.columnconfigure(1, weight=1, uniform="cam")
        for k, ch in enumerate(self.channels):
            self._build_cam_panel(ch, cams).grid(row=0, column=k, sticky="nsew", padx=3)

        sliders = ttk.Frame(vision)
        sliders.pack(fill="x", pady=(6, 0))
        ttk.Label(sliders, text="Confidence %:").pack(side="left")
        tk.Scale(sliders, variable=self.conf_var, from_=5, to=95,
                 orient="horizontal", length=120, showvalue=True).pack(side="left", padx=4)
        ttk.Label(sliders, text="IoU %:").pack(side="left", padx=(10, 0))
        tk.Scale(sliders, variable=self.iou_var, from_=5, to=95,
                 orient="horizontal", length=120, showvalue=True).pack(side="left", padx=4)
        ttk.Label(sliders, text="Wrong-item conf %:").pack(side="left", padx=(10, 0))
        tk.Scale(sliders, variable=self.mismatch_conf_var, from_=5, to=95,
                 orient="horizontal", length=120, showvalue=True).pack(side="left", padx=4)
        ttk.Label(sliders, text="(shared by both cameras)",
                  foreground="#666").pack(side="left", padx=8)

        zt = ttk.Frame(vision)
        zt.pack(fill="x", pady=(6, 0))
        ttk.Label(zt, text="GRAND TOTAL (all zones, both cameras):",
                  font=("Segoe UI", 9, "bold")).pack(side="left", padx=4)
        ttk.Label(zt, textvariable=self.zone_total_qty_var,
                  foreground="#0877c9", font=("Segoe UI", 12, "bold")).pack(side="left", padx=8)
        ttk.Button(zt, text="⬇ SAVE ZONE REPORT",
                   command=self.save_zone_report).pack(side="left", padx=10)

        self.build_weighing_panel(tab)

    def _build_cam_panel(self, ch, parent):
        panel = ttk.LabelFrame(parent, text=ch.title, padding=4)

        top = ttk.Frame(panel)
        top.pack(fill="x")
        ttk.Label(top, text="Cam index:").pack(side="left")
        ttk.Combobox(top, textvariable=ch.index_var, width=3, state="readonly",
                     values=[0, 1, 2, 3, 4, 5]).pack(side="left", padx=3)
        ch.cam_button = ttk.Button(top, text="START",
                                   command=lambda c=ch: self.toggle_camera(c))
        ch.cam_button.pack(side="left", padx=4)

        ch.canvas = tk.Canvas(panel, bg="#111", highlightthickness=0, width=420, height=300)
        ch.canvas.pack(fill="both", expand=True, pady=3)
        ch.canvas.bind("<ButtonPress-1>", lambda e, c=ch: self.on_canvas_press(e, c))
        ch.canvas.bind("<B1-Motion>", lambda e, c=ch: self.on_canvas_drag(e, c))
        ch.canvas.bind("<ButtonRelease-1>", lambda e, c=ch: self.on_canvas_release(e, c))

        ch.inspection_toolbar = ttk.Frame(panel)
        ch.inspection_toolbar.pack(fill="x", pady=2)
        ttk.Label(ch.inspection_toolbar, textvariable=ch.roi_info_var,
                  foreground="#0877c9", font=("Segoe UI", 9, "bold")).pack(side="left", padx=2)
        ttk.Button(ch.inspection_toolbar, text="CLEAR ROI",
                   command=lambda c=ch: self.clear_roi(c)).pack(side="left", padx=2)
        ttk.Button(ch.inspection_toolbar, text="SET BASELINE",
                   command=lambda c=ch: self.set_baseline(c)).pack(side="left", padx=2)
        ttk.Button(ch.inspection_toolbar, text="CLEAR BASELINE",
                   command=lambda c=ch: self.clear_baseline(c)).pack(side="left", padx=2)

        ch.banner = tk.Label(panel, textvariable=ch.banner_var, bg="#607d8b", fg="white",
                             pady=4, font=("Segoe UI", 10, "bold"), wraplength=420)
        ch.banner.pack(fill="x", pady=3)

        ttk.Label(panel, textvariable=ch.counts_var,
                  font=("Consolas", 9)).pack(anchor="w", padx=2)

        zp = ttk.LabelFrame(panel, text="INVENTORY ZONES", padding=4)
        zp.pack(fill="x", pady=(4, 0))
        zr = ttk.Frame(zp)
        zr.pack(fill="x")
        ttk.Label(zr, textvariable=ch.zone_summary_var,
                  foreground="#0877c9", font=("Segoe UI", 9, "bold")).pack(side="left", padx=2)
        ttk.Button(zr, text="CLEAR ZONES",
                   command=lambda c=ch: self.clear_all_zones(c)).pack(side="left", padx=3)
        ch.zone_rows_frame = ttk.Frame(zp)
        ch.zone_rows_frame.pack(fill="x", pady=2)
        self._rebuild_zone_rows(ch)
        return panel

    def build_weighing_panel(self, parent):
        panel = ttk.LabelFrame(parent, text="WEIGHING — 4 CHANNEL", padding=6)
        panel.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        cards = ttk.Frame(panel)
        cards.pack(fill="both", expand=True)
        for i in range(4):
            r, c = i // 2, i % 2
            cards.rowconfigure(r, weight=1)
            cards.columnconfigure(c, weight=1)
            card = ttk.LabelFrame(cards, text=f"MACHINE {i+1}", padding=8)
            card.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)

            ttk.Label(card, textvariable=self.weight_vars[i],
                      font=("Segoe UI", 22, "bold"), foreground="#0877c9").pack()
            ttk.Label(card, textvariable=self.state_vars[i]).pack()

            btn = ttk.Frame(card)
            btn.pack(fill="x", pady=4)
            ttk.Button(btn, text="TARE",
                       command=lambda n=i+1: self.tare(n)).pack(side="left", expand=True, fill="x", padx=2)
            ttk.Label(btn, text="Ref kg").pack(side="left", padx=2)
            ttk.Entry(btn, textvariable=self.reference_vars[i], width=5).pack(side="left", padx=2)
            ttk.Button(btn, text="CALIB",
                       command=lambda n=i+1: self.span_calibrate(n)).pack(side="left", padx=2)

        total = tk.Frame(panel, bg="#173d63", padx=10, pady=6)
        total.pack(fill="x", pady=6)
        tk.Label(total, text="COMBINED TOTAL", bg="#173d63", fg="white").pack(side="left")
        tk.Label(total, textvariable=self.total_var, bg="#173d63", fg="white",
                 font=("Segoe UI", 18, "bold")).pack(side="right")

        ctrl = ttk.LabelFrame(panel, text="CONTROLS", padding=4)
        ctrl.pack(fill="x", pady=4)
        for label, cmd in [
            ("ZERO ALL", self.zero_all),
            ("START", lambda: self.send("RUN")),
            ("STOP", lambda: self.send("STOP")),
            ("GET", lambda: self.send("GET")),
        ]:
            ttk.Button(ctrl, text=label, command=cmd).pack(
                side="left", expand=True, fill="x", padx=2)

        thr = ttk.LabelFrame(panel, text="EMPTY THRESHOLD (g)", padding=4)
        thr.pack(fill="x", pady=4)
        for i in range(4):
            row = ttk.Frame(thr)
            row.pack(fill="x")
            ttk.Label(row, text=f"M{i+1}", width=4).pack(side="left")
            ttk.Entry(row, textvariable=self.threshold_vars[i], width=6).pack(side="left")
            ttk.Button(row, text="APPLY",
                       command=lambda n=i+1: self.apply_threshold(n)).pack(side="left", padx=2)

    def build_inventory_tab(self):
        tab = self.make_scrollable(self.inventory_tab)

        self.alert_banner_label = tk.Label(tab, textvariable=self.alert_banner_var,
                                           bg="#1b5e20", fg="white", padx=10, pady=8,
                                           font=("Segoe UI", 12, "bold"))
        self.alert_banner_label.pack(fill="x", pady=(0, 8))

        grand = tk.Frame(tab, bg="#0e4624", padx=12, pady=8)
        grand.pack(fill="x", pady=6)
        tk.Label(grand, text="GRAND TOTAL WEIGHT", bg="#0e4624", fg="white",
                 font=("Segoe UI", 11, "bold")).pack(side="left")
        tk.Label(grand, textvariable=self.grand_weight_var, bg="#0e4624", fg="white",
                 font=("Segoe UI", 18, "bold")).pack(side="left", padx=15)
        tk.Label(grand, text="GRAND TOTAL QUANTITY", bg="#0e4624", fg="white",
                 font=("Segoe UI", 11, "bold")).pack(side="right")
        tk.Label(grand, textvariable=self.grand_quantity_var, bg="#0e4624", fg="white",
                 font=("Segoe UI", 18, "bold")).pack(side="right", padx=15)

        ttk.Label(tab, text="INVENTORY DASHBOARD", font=("Segoe UI", 14, "bold")).pack(anchor="w")
        cols = ("machine", "item", "unit", "unitweight", "liveweight", "liveqty",
                "totalweight", "totalqty", "lowlimit", "status")
        heads = ["Machine", "Item", "Unit", "Unit Wt (g)", "Live Wt (g)", "Live Qty",
                 "Total Wt (g)", "Total Qty", "Low Limit", "Status"]
        widths = [80, 140, 70, 85, 85, 70, 90, 80, 70, 70]
        self.tree = ttk.Treeview(tab, columns=cols, show="headings", height=5)
        for c, h, w in zip(cols, heads, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="x", pady=5)
        self.tree.tag_configure("low", background="#ffcdd2")
        self.tree.tag_configure("ok", background="white")

        setup = ttk.LabelFrame(tab, text="ITEM CONFIGURATION", padding=8)
        setup.pack(fill="x", pady=6)
        for i in range(4):
            row = ttk.Frame(setup)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=f"MACHINE {i+1}", width=12).pack(side="left")
            ttk.Label(row, text="Item").pack(side="left")
            ttk.Entry(row, textvariable=self.item_vars[i], width=18).pack(side="left", padx=3)
            ttk.Label(row, text="Type").pack(side="left")
            ttk.Combobox(row, textvariable=self.unit_vars[i], width=10,
                         values=["piece", "nut", "bolt", "washer", "component",
                                 "kg", "g", "bag", "box"]).pack(side="left", padx=3)
            ttk.Label(row, text="Unit Wt g").pack(side="left")
            ttk.Entry(row, textvariable=self.unit_weight_vars[i], width=10).pack(side="left", padx=3)
            ttk.Label(row, text="Low Stock").pack(side="left")
            ttk.Entry(row, textvariable=self.low_stock_vars[i], width=6).pack(side="left", padx=3)

        stock = ttk.LabelFrame(tab, text="STOCK CONTROL", padding=8)
        stock.pack(fill="x", pady=6)

        ttk.Checkbutton(stock,
                        text="Auto-commit detected changes (no manual CONFIRM needed)",
                        variable=self.auto_commit_var).pack(anchor="w", pady=(0, 6))

        for i in range(4):
            row = ttk.Frame(stock)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=f"MACHINE {i+1}", width=12).pack(side="left")
            ttk.Button(row, text="CALIBRATE UNIT WT",
                       command=lambda n=i+1: self.calibrate_unit_weight(n)).pack(side="left", padx=3)
            ttk.Button(row, text="ADD TO STOCK",
                       command=lambda n=i+1: self.add_to_stock(n)).pack(side="left", padx=3)
            ttk.Button(row, text="USE ITEM",
                       command=lambda n=i+1: self.use_item(n)).pack(side="left", padx=3)
            ttk.Button(row, text="RESET",
                       command=lambda n=i+1: self.reset_stock(n)).pack(side="left", padx=3)
            ttk.Button(row, text="✓ CONFIRM",
                       command=lambda n=i+1: self.confirm_delta(n)).pack(side="left", padx=2)
            ttk.Button(row, text="✗ IGNORE",
                       command=lambda n=i+1: self.ignore_delta(n)).pack(side="left", padx=2)
            ttk.Label(row, textvariable=self.delta_banner_vars[i],
                      foreground="#b71c1c",
                      font=("Segoe UI", 9, "bold")).pack(side="left", padx=6)

        ttk.Button(stock, text="RESET ALL STOCK", command=self.reset_all_stock).pack(anchor="w", pady=4)

        btns = ttk.Frame(tab)
        btns.pack(fill="x", pady=5)
        ttk.Button(btns, text="SAVE INVENTORY", command=self.save_inventory).pack(side="left", padx=3)
        ttk.Button(btns, text="REFRESH", command=self.refresh_inventory).pack(side="left", padx=3)
        ttk.Button(btns, text="⬇ DOWNLOAD CSV",
                   command=self.download_csv).pack(side="left", padx=3)
        ttk.Label(btns, text=f"(ledger: {os.path.basename(CSV_FILE)})",
                  foreground="#555").pack(side="left", padx=8)

        self.refresh_inventory()

    def build_email_tab(self):
        tab = self.make_scrollable(self.email_tab)
        ttk.Label(tab, text="LOW STOCK ALERT & EMAIL NOTIFICATION",
                  font=("Segoe UI", 14, "bold")).pack(anchor="w")
        ttk.Label(tab,
                  text="When any tracked item's quantity falls below its LOW STOCK "
                       "limit, the dashboard banner turns red and an email is sent."
                  ).pack(anchor="w", pady=5)

        frm = ttk.LabelFrame(tab, text="SMTP SETTINGS", padding=10)
        frm.pack(fill="x", pady=8)
        ttk.Checkbutton(frm, text="Enable email alerts",
                        variable=self.email_enabled_var).grid(row=0, column=0, columnspan=4, sticky="w", pady=4)
        ttk.Label(frm, text="SMTP host").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(frm, textvariable=self.email_host_var, width=30).grid(row=1, column=1, sticky="w", padx=5)
        ttk.Label(frm, text="Port").grid(row=1, column=2, sticky="w", padx=(15, 0))
        ttk.Entry(frm, textvariable=self.email_port_var, width=8).grid(row=1, column=3, sticky="w", padx=5)
        ttk.Checkbutton(frm, text="Use STARTTLS (587)",
                        variable=self.email_tls_var).grid(row=2, column=0, columnspan=2, sticky="w", pady=3)
        ttk.Label(frm, text="Username").grid(row=3, column=0, sticky="w", pady=3)
        ttk.Entry(frm, textvariable=self.email_user_var, width=30).grid(row=3, column=1, sticky="w", padx=5)
        ttk.Label(frm, text="Password").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Entry(frm, textvariable=self.email_pass_var, width=30, show="*").grid(row=4, column=1, sticky="w", padx=5)
        ttk.Label(frm, text="From address").grid(row=5, column=0, sticky="w", pady=3)
        ttk.Entry(frm, textvariable=self.email_from_var, width=30).grid(row=5, column=1, sticky="w", padx=5)
        ttk.Label(frm, text="To address(es)").grid(row=6, column=0, sticky="w", pady=3)
        ttk.Entry(frm, textvariable=self.email_to_var, width=60).grid(row=6, column=1, columnspan=3, sticky="w", padx=5)

        btns = ttk.Frame(tab)
        btns.pack(fill="x", pady=6)
        ttk.Button(btns, text="SAVE EMAIL SETTINGS",
                   command=self.save_email_settings).pack(side="left", padx=3)
        ttk.Button(btns, text="SEND TEST EMAIL",
                   command=self.test_email).pack(side="left", padx=3)

        ttk.Label(tab, text="ALERT / EMAIL LOG",
                  font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 2))
        self.alert_log = tk.Text(tab, height=10, font=("Consolas", 9))
        self.alert_log.pack(fill="both", expand=True)

    # =================================================================
    # SERIAL / WEIGHING (unchanged)
    # =================================================================
    def refresh_ports(self):
        if not HAS_SERIAL:
            return
        ports = [p.device for p in serial.tools.list_ports.comports()]
        self.port_box["values"] = ports
        if ports and not self.port.get():
            self.port.set(ports[0])

    def toggle_connection(self):
        if self.ser and self.ser.is_open:
            self.disconnect()
            return
        if not HAS_SERIAL:
            messagebox.showerror("Serial", "pyserial is not installed.")
            return
        if not self.port.get():
            messagebox.showwarning("COM PORT", "Select ESP32 COM port.")
            return
        try:
            self.ser = serial.Serial(self.port.get(), 115200, timeout=0.15, write_timeout=2)
            time.sleep(2)
            self.ser.reset_input_buffer()
            self.reader_active = True
            threading.Thread(target=self.reader, daemon=True).start()
            self.connection.set("CONNECTED")
            self.connect_button.configure(text="DISCONNECT")
            self.status.set("Connected. Fast adaptive filtering enabled.")
            self.send("RUN")
            self.root.after(800, self.push_thresholds)
        except Exception as e:
            messagebox.showerror("Connection Error", str(e))

    def push_thresholds(self):
        for i in range(4):
            try:
                v = float(self.threshold_vars[i].get())
                self.send(f"THRESHOLD,{i+1},{v}", False)
            except ValueError:
                pass

    def disconnect(self):
        self.reader_active = False
        try:
            if self.ser:
                self.ser.close()
        except Exception:
            pass
        self.ser = None
        self.connection.set("DISCONNECTED")
        self.connect_button.configure(text="CONNECT")

    def reader(self):
        while self.reader_active:
            try:
                if not self.ser or not self.ser.is_open:
                    break
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                if line:
                    self.rx.put(line)
            except Exception as e:
                self.rx.put("SERIAL_ERROR," + str(e))
                break

    def send(self, command, show_error=True):
        if not self.ser or not self.ser.is_open:
            if show_error:
                messagebox.showerror("ESP32", "Connect ESP32 first.")
            return False
        try:
            self.ser.write((command + "\n").encode("ascii"))
            self.ser.flush()
            self.write_log(">> " + command)
            return True
        except Exception as e:
            if show_error:
                messagebox.showerror("Serial", str(e))
            return False

    def write_log(self, message):
        self.log.insert("end", str(message) + "\n")
        self.log.see("end")

    def log_alert(self, message):
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        widget = getattr(self, "alert_log", None)
        if widget is None:
            try:
                self.log.insert("end", f"[{stamp}] {message}\n")
                self.log.see("end")
            except Exception:
                print(f"[{stamp}] {message}")
            return
        widget.insert("end", f"[{stamp}] {message}\n")
        widget.see("end")

    def zero_all(self):
        if messagebox.askyesno("ZERO ALL", "Remove all objects from all four platforms?"):
            self.send("ZERO_ALL")
            for f in self.filters:
                f.reset(0.0)
            self.status.set("Zeroing all platforms…")

    def tare(self, n):
        if messagebox.askyesno("TARE", f"Tare Machine {n}?"):
            self.send(f"TARE,{n}")
            self.filters[n-1].reset(0.0)

    def span_calibrate(self, n):
        try:
            kg = float(self.reference_vars[n-1].get())
            if kg <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Reference Weight", "Enter a positive reference weight in kg.")
            return
        if not messagebox.askyesno(
            "SPAN CALIBRATION",
            f"Machine {n}\n\n"
            "Step 1 — remove all weight.\n"
            "Step 2 — system captures empty baseline.\n"
            f"Step 3 — place {kg:g} kg when prompted.\n"
            "Step 4 — system takes ONE 20-second average and saves.\n\nContinue?"):
            return
        self.pending_calibration = (n, kg)
        self.send(f"SPAN_ZERO,{n}")
        self.status.set(f"Machine {n}: capturing empty baseline…")

    def apply_threshold(self, n):
        try:
            grams = float(self.threshold_vars[n-1].get())
            if grams < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Threshold", "Enter a valid threshold in grams.")
            return
        self.send(f"THRESHOLD,{n},{grams}")
        self.save_config()
        self.status.set(f"Machine {n} threshold = {grams:g} g.")

    # =================================================================
    # VISION — MODEL LOADING
    # =================================================================
    def load_model_async(self):
        model_path = DEFAULT_MODEL
        if not os.path.exists(model_path):
            self.model_status_var.set(f"Model not found: {os.path.basename(model_path)}")
            print(f"[WARN] Model file missing: {model_path}")
            return
        self.model_status_var.set("Model: loading…")

        def _load():
            try:
                m = YOLO(model_path)
                self.model = m
                self.class_names = _normalize_class_names(getattr(m, "names", {}) or {})
                if self.class_names:
                    clist = ", ".join(f"{k}={v}" for k, v in sorted(self.class_names.items()))
                else:
                    clist = "(no class names reported)"
                self.model_status_var.set(
                    f"Model: {os.path.basename(model_path)} — classes: {clist}")
                self.log_alert(f"MODEL LOADED: {os.path.basename(model_path)}")
                self.log_alert(f"CLASSES: {clist}")
                if len(self.class_names) != 4:
                    self.log_alert(
                        f"WARNING: model reports {len(self.class_names)} classes, "
                        f"expected 4 (2 nuts + 2 bolts). Check the .pt file.")
            except Exception as e:
                self.model_status_var.set(f"Load failed: {e}")
                self.log_alert(f"MODEL LOAD FAILED: {e}")
        threading.Thread(target=_load, daemon=True).start()

    def _open_capture(self, idx):
        if sys.platform == "win32":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

        for be in backends:
            try:
                cap = cv2.VideoCapture(idx, be) if be != cv2.CAP_ANY else cv2.VideoCapture(idx)
            except Exception:
                continue
            if cap is None or not cap.isOpened():
                try: cap.release()
                except Exception: pass
                continue
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            ok = False
            for _ in range(20):
                ret, fr = cap.read()
                if ret and fr is not None and getattr(fr, "size", 0) > 0 and fr.mean() > 1.0:
                    ok = True
                    break
                time.sleep(0.05)
            if ok:
                return cap, be
            try: cap.release()
            except Exception: pass
        return None, None

    def toggle_camera(self, ch):
        if ch.running:
            self.stop_camera(ch)
        else:
            self.start_camera(ch)

    def toggle_all_cameras(self):
        if any(c.running for c in self.channels):
            for c in self.channels:
                if c.running:
                    self.stop_camera(c)
        else:
            for c in self.channels:
                self.start_camera(c)
        self._sync_all_button()

    def _sync_all_button(self):
        running = any(c.running for c in self.channels)
        self.cam_all_button.configure(
            text="STOP ALL CAMERAS" if running else "START BOTH CAMERAS")

    def start_camera(self, ch):
        if not (HAS_CV and HAS_PIL):
            messagebox.showerror("Vision", "opencv-python / pillow are not installed.")
            return
        if ch.running:
            return
        idx = ch.index_var.get()
        for o in self.channels:
            if o is not ch and o.running and o.index_var.get() == idx:
                messagebox.showerror(
                    "Camera",
                    f"Camera index {idx} is already used by {o.title}.\n"
                    "Choose a different index for this camera.")
                return
        self.status.set(f"Opening {ch.title} (index {idx})…")
        self.root.update_idletasks()

        cap, be = self._open_capture(idx)
        if cap is None:
            messagebox.showerror(
                "Camera",
                f"{ch.title}: cannot open camera index {idx}.\n\n"
                "• Try another index in this camera's dropdown\n"
                "• Close Teams / Zoom / browser tabs using the camera\n"
                "• Windows Settings → Privacy → Camera → allow desktop apps\n"
                "• Use separate USB ports (ideally different USB controllers) for the two cameras"
            )
            self.status.set(f"{ch.title}: open failed.")
            return

        ch.running = True
        ch._frame_counter = ch.cid            # stagger inference between the two cameras
        ch.cam_button.configure(text="STOP")
        ch.thread = threading.Thread(target=self.camera_loop, args=(ch, cap), daemon=True)
        ch.thread.start()
        be_name = {cv2.CAP_DSHOW: "DSHOW", cv2.CAP_MSMF: "MSMF",
                   cv2.CAP_ANY: "DEFAULT"}.get(be, str(be))
        self.status.set(f"{ch.title} started on index {idx} ({be_name}).")
        self._sync_all_button()

    def stop_camera(self, ch):
        ch.running = False
        if ch.thread:
            ch.thread.join(timeout=2.0)
            ch.thread = None
        ch.cam_button.configure(text="START")
        if ch.image_item:
            ch.canvas.delete(ch.image_item)
            ch.image_item = None
        try:
            while True:
                ch.queue.get_nowait()
        except queue.Empty:
            pass
        self.status.set(f"{ch.title} stopped.")
        self._sync_all_button()

    # =================================================================
    # MODE
    # =================================================================
    def _on_mode_change(self):
        mode = self.zone_mode_var.get()
        for ch in self.channels:
            if mode == "inspection":
                ch.inspection_toolbar.pack(fill="x", pady=2, before=ch.banner)
            else:
                try:
                    ch.inspection_toolbar.pack_forget()
                except Exception:
                    pass
        if mode == "inspection":
            self.status.set("Inspection mode — draw ROI on each camera, then SET BASELINE.")
        else:
            self.status.set("Zone mode — draw up to 2 boxes per camera; adjust per-box confidence.")

    # =================================================================
    # ZONE MANAGEMENT (per camera)
    # =================================================================
    def _configure_zone(self, ch, rect):
        zone_number = ch.zone_offset + len(ch.zones) + 1
        if not self.class_names:
            messagebox.showerror(
                "Model not loaded",
                "Cannot configure zones until the YOLO model is loaded.",
                parent=self.root)
            return False

        name = simpledialog.askstring(
            "Inventory Configuration",
            f"BOX {zone_number}  ({ch.title})\n\nEnter inventory item name:",
            parent=self.root)
        if name is None or not name.strip():
            return False

        class_list = "\n".join(f"{cid}: {cname}" for cid, cname in sorted(self.class_names.items()))
        selected_class = simpledialog.askstring(
            "Detection Class",
            "Select the YOLO class id to detect:\n\n" + class_list,
            initialvalue=str(sorted(self.class_names.keys())[0]),
            parent=self.root)
        if selected_class is None:
            return False
        try:
            matched_id = int(selected_class.strip())
            if matched_id not in self.class_names:
                raise ValueError
        except ValueError:
            matched_id = None
            for cid, cname in self.class_names.items():
                if cname.lower() == selected_class.strip().lower():
                    matched_id = cid
                    break
            if matched_id is None:
                messagebox.showerror("Invalid Class",
                                     "Please enter a valid class id or name.",
                                     parent=self.root)
                return False

        default_conf = int(self.conf_var.get())
        conf = simpledialog.askinteger(
            "Per-Box Confidence",
            f"Confidence for BOX {zone_number} ({name}) in percent (1–99):\n\n"
            "Higher = stricter (fewer false positives).\n"
            "Lower = more sensitive (may misfire on similar items).",
            minvalue=1, maxvalue=99, initialvalue=default_conf, parent=self.root)
        if conf is None:
            return False

        new_zone = {
            "rect": rect,
            "name": name.strip(),
            "class_id": matched_id,
            "confidence": conf / 100.0,
            "quantity": 0,
            "class_name": self.class_names.get(matched_id, str(matched_id)),
            "cam_title": ch.title,
            "ref_size": None,
            "size_tol": DEFAULT_SIZE_TOL,
            "_bad_streak": 0, "_ok_streak": 0,
            "alarm": False, "issues": [],
            "_alarm_reported": False, "_last_alarm_mail": 0.0,
            "_last_primary": [],
        }
        with ch.zones_lock:
            ch.zones.append(new_zone)

        self.log_alert(
            f"BOX {zone_number} ({ch.title}) created: {name} | "
            f"class={self.class_names[matched_id]} | conf={conf}%")
        self._rebuild_zone_rows(ch)
        return True

    def _rebuild_zone_rows(self, ch):
        for w in ch.zone_rows_frame.winfo_children():
            w.destroy()

        with ch.zones_lock:
            zone_snapshot = list(ch.zones)

        if not zone_snapshot:
            ttk.Label(ch.zone_rows_frame,
                      text="No zones yet — switch to zone mode and drag on the video.",
                      foreground="#666").pack(anchor="w", padx=4, pady=4)
            ch.zone_summary_var.set("No zones configured")
            return

        ch.zone_summary_var.set(f"Zones: {len(zone_snapshot)}/{MAX_ZONES_PER_CAM}")

        for idx, z in enumerate(zone_snapshot):
            box_no = ch.zone_offset + idx + 1
            row = ttk.Frame(ch.zone_rows_frame)
            row.pack(fill="x", pady=(2, 0))

            c_bgr = ZONE_COLORS_BGR[(ch.zone_offset + idx) % len(ZONE_COLORS_BGR)]
            color_hex = "#%02x%02x%02x" % (c_bgr[2], c_bgr[1], c_bgr[0])
            swatch = tk.Canvas(row, width=14, height=14, highlightthickness=0)
            swatch.create_rectangle(0, 0, 14, 14, fill=color_hex, outline="")
            swatch.pack(side="left", padx=(0, 4))

            ttk.Label(row,
                      text=f"BOX {box_no}: {z['name']} ({self.class_names.get(z['class_id'], z['class_id'])})",
                      font=("Segoe UI", 9, "bold"), width=26).pack(side="left")

            ttk.Label(row, text="Conf%").pack(side="left", padx=(4, 1))
            conf_slider = tk.Scale(
                row, from_=1, to=99, orient="horizontal", length=90, resolution=1,
                command=lambda v, zone=z: self._on_zone_conf_change(zone, v))
            conf_slider.set(int(round(z["confidence"] * 100)))
            conf_slider.pack(side="left", padx=1)

            qty_lbl = ttk.Label(row, text=f"Qty: {z['quantity']}",
                                foreground="#0877c9", font=("Segoe UI", 11, "bold"))
            qty_lbl.pack(side="left", padx=6)

            def _delete_zone(zone=z, chan=ch):
                with chan.zones_lock:
                    if zone in chan.zones:
                        chan.zones.remove(zone)
                self._rebuild_zone_rows(chan)
                self.log_alert(f"Zone '{zone['name']}' deleted.")
            ttk.Button(row, text="✗", width=3, command=_delete_zone).pack(side="left", padx=(4, 0))
            z["_qty_lbl"] = qty_lbl

            row2 = ttk.Frame(ch.zone_rows_frame)
            row2.pack(fill="x", pady=(0, 3))
            ttk.Label(row2, text="", width=2).pack(side="left")
            status_lbl = ttk.Label(row2, text="✓ OK", foreground="#1b5e20",
                                   font=("Segoe UI", 9, "bold"), width=20)
            status_lbl.pack(side="left")
            z["_status_lbl"] = status_lbl
            size_lbl = ttk.Label(row2, foreground="#555", width=20)
            size_lbl.pack(side="left", padx=2)
            z["_size_lbl"] = size_lbl
            self._refresh_size_label(z)
            ttk.Button(row2, text="LEARN SIZE",
                       command=lambda zone=z: self.learn_zone_size(zone)).pack(side="left", padx=1)
            ttk.Button(row2, text="CLR",
                       width=5,
                       command=lambda zone=z: self.clear_zone_size(zone)).pack(side="left", padx=1)
            ttk.Label(row2, text="Tol%").pack(side="left", padx=(4, 1))
            tol_slider = tk.Scale(
                row2, from_=5, to=60, orient="horizontal", length=70, resolution=1,
                command=lambda v, zone=z: zone.__setitem__("size_tol", float(v)))
            tol_slider.set(int(z.get("size_tol", DEFAULT_SIZE_TOL)))
            tol_slider.pack(side="left")

    def _on_zone_conf_change(self, zone, value_str):
        try:
            zone["confidence"] = max(0.01, min(0.99, float(value_str) / 100.0))
        except ValueError:
            pass

    def _refresh_size_label(self, zone):
        lbl = zone.get("_size_lbl")
        if lbl is None:
            return
        ref = zone.get("ref_size")
        try:
            if ref:
                lbl.configure(text=f"Size ref: {ref['long']:.0f}×{ref['short']:.0f}px")
            else:
                lbl.configure(text="Size: not learned")
        except Exception:
            pass

    def learn_zone_size(self, zone):
        """Learn the correct item size from what is CURRENTLY in this box.
        Fill the box with only the correct items first, then press LEARN SIZE."""
        boxes = list(zone.get("_last_primary", []))
        if not boxes:
            messagebox.showwarning(
                "Learn size",
                "No correct items are detected in this box right now.\n"
                "Put only the correct items in the box (camera running, zone mode) and retry.")
            return
        shorts = sorted(_short_long(b)[0] for b in boxes)
        longs = sorted(_short_long(b)[1] for b in boxes)
        zone["ref_size"] = {"short": shorts[len(shorts) // 2],
                            "long": longs[len(longs) // 2], "n": len(boxes)}
        zone["_bad_streak"] = 0
        self._refresh_size_label(zone)
        self.log_alert(f"Zone '{zone['name']}': size learned from {len(boxes)} items "
                       f"({zone['ref_size']['long']}×{zone['ref_size']['short']} px).")
        if len(boxes) < 3:
            messagebox.showinfo("Learn size",
                                f"Learned from only {len(boxes)} item(s). "
                                "3+ items give a steadier reference.")

    def clear_zone_size(self, zone):
        zone["ref_size"] = None
        self._refresh_size_label(zone)
        self.log_alert(f"Zone '{zone['name']}': size reference cleared.")

    def _beep(self):
        def _b():
            try:
                import winsound
                winsound.Beep(1200, 250); winsound.Beep(900, 250)
            except Exception:
                try: self.root.bell()
                except Exception: pass
        threading.Thread(target=_b, daemon=True).start()

    def clear_all_zones(self, ch):
        if not ch.zones:
            return
        if not messagebox.askyesno("Clear Zones", f"Remove all zones of {ch.title}?"):
            return
        with ch.zones_lock:
            ch.zones.clear()
        self._rebuild_zone_rows(ch)
        self.log_alert(f"{ch.title}: all zones cleared.")

    def save_zone_report(self):
        rows = []
        for ch in self.channels:
            with ch.zones_lock:
                for idx, z in enumerate(ch.zones):
                    rows.append((ch, ch.zone_offset + idx + 1, z))
        if not rows:
            messagebox.showinfo("Zone Report", "No inventory zones configured.")
            return
        filename = datetime.now().strftime("zone_inventory_%Y%m%d_%H%M%S.csv")
        filepath = os.path.join(ZONE_REPORT_DIR, filename)
        total_qty = sum(z["quantity"] for _, _, z in rows)
        try:
            with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["Camera", "Zone", "Item Name", "Class",
                            "Confidence %", "Quantity", "Status"])
                for ch, box_no, z in rows:
                    w.writerow([
                        f"Cam {ch.cid + 1}",
                        f"Box {box_no}",
                        z["name"],
                        self.class_names.get(z["class_id"], z["class_id"]),
                        int(round(z["confidence"] * 100)),
                        z["quantity"],
                        ("WRONG ITEM/SIZE" if z.get("alarm") else "OK"),
                    ])
                w.writerow([])
                w.writerow(["TOTAL", "", "", "", "", total_qty, ""])
            self.log_alert(f"Zone report saved: {filepath}")
            messagebox.showinfo("Zone Report", f"Saved to:\n{filepath}")
        except Exception as e:
            messagebox.showerror("Zone Report", f"Save failed: {e}")

    # =================================================================
    # CAMERA LOOP (one thread per camera)
    # =================================================================
    def _predict(self, source, conf):
        with self.model_lock:
            return self.model.predict(source=source, conf=conf,
                                      iou=self.iou_var.get() / 100.0, verbose=False)

    def camera_loop(self, ch, cap):
        for _ in range(15):
            ok, fr = cap.read()
            if ok and fr is not None and fr.mean() > 1.0:
                break
            time.sleep(0.03)

        empty_reads = 0
        consecutive_black = 0
        cached_detections = []
        cached_counts = {}
        cached_changed = []

        while ch.running:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                empty_reads += 1
                if empty_reads > 100:
                    ch.queue.put(("ERROR",
                        f"{ch.title} stopped returning frames. Check USB / driver.", {}, []))
                    break
                time.sleep(0.02)
                continue
            empty_reads = 0

            if frame.mean() < 1.0:
                consecutive_black += 1
                if consecutive_black < 30:
                    time.sleep(0.02)
                    continue
            else:
                consecutive_black = 0

            ch.frame_size = (frame.shape[1], frame.shape[0])
            mode = self.zone_mode_var.get()
            roi = ch.roi

            ch._frame_counter = (ch._frame_counter + 1) % INFER_EVERY_N_FRAMES
            do_infer = (ch._frame_counter == 0)

            # ---------- INSPECTION MODE ----------
            if mode == "inspection":
                if do_infer and roi is not None and self.model is not None:
                    rx1, ry1, rx2, ry2 = roi
                    crop = frame[ry1:ry2, rx1:rx2]
                    detections = []
                    current_counts = defaultdict(int)
                    try:
                        results = self._predict(crop, self.conf_var.get() / 100.0)
                        r = results[0]
                        if r.boxes is not None:
                            for box in r.boxes:
                                cid = int(box.cls.item())
                                cnf = float(box.conf.item())
                                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                                detections.append({
                                    "class_id": cid,
                                    "class_name": self.class_names.get(cid, f"cls{cid}"),
                                    "conf": cnf,
                                    "box": (int(bx1 + rx1), int(by1 + ry1),
                                            int(bx2 + rx1), int(by2 + ry1)),
                                })
                    except Exception as e:
                        self.log_alert(f"YOLO predict error ({ch.title}): {e}")

                    detections = _resolve_class_conflicts(detections)
                    for d in detections:
                        current_counts[d["class_id"]] += 1

                    with ch.det_lock:
                        ch.current_counts = dict(current_counts)
                        ch.current_detections = detections

                    base = ch.baseline_counts
                    changed_classes = []
                    if base is not None:
                        for cid in set(base.keys()) | set(current_counts.keys()):
                            if base.get(cid, 0) != current_counts.get(cid, 0):
                                changed_classes.append(cid)

                    cached_detections = detections
                    cached_counts = dict(current_counts)
                    cached_changed = changed_classes

                annotated = frame.copy()
                if roi is not None:
                    rx1, ry1, rx2, ry2 = roi
                    cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (0, 255, 0), 2)
                    cv2.putText(annotated, "ROI", (rx1 + 5, max(ry1 - 8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                base = ch.baseline_counts
                drawn_per_class = defaultdict(int)
                for d in cached_detections:
                    cid = d["class_id"]
                    color = _color_for_class(cid)
                    if base is not None and cid in cached_changed \
                       and drawn_per_class[cid] >= base.get(cid, 0):
                        color = (0, 0, 255)
                    drawn_per_class[cid] += 1
                    x1, y1, x2, y2 = d["box"]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"{d['class_name']} {d['conf']:.2f}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                    cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            # ---------- ZONES MODE ----------
            else:
                annotated = frame.copy()

                if do_infer and self.model is not None:
                    with ch.zones_lock:
                        zones_snapshot = list(ch.zones)

                    if zones_snapshot:
                        min_conf = min(z["confidence"] for z in zones_snapshot)
                        try:
                            results = self._predict(
                                frame,
                                max(0.01, min(min_conf, self.mismatch_conf_var.get() / 100.0)))
                            r = results[0]
                            global_dets = []
                            if r.boxes is not None:
                                for box in r.boxes:
                                    cid = int(box.cls.item())
                                    cnf = float(box.conf.item())
                                    bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                                    global_dets.append({
                                        "class_id": cid,
                                        "class_name": self.class_names.get(cid, f"cls{cid}"),
                                        "conf": cnf,
                                        "box": (int(bx1), int(by1), int(bx2), int(by2)),
                                    })
                            global_dets = _resolve_class_conflicts(global_dets)

                            mm_conf = self.mismatch_conf_var.get() / 100.0
                            for z in zones_snapshot:
                                qty, issues, prim = _analyze_zone(z, global_dets, mm_conf)
                                z["quantity"] = qty
                                z["_last_primary"] = prim
                                if issues:
                                    z["_bad_streak"] += 1
                                    z["_ok_streak"] = 0
                                    z["issues"] = issues
                                else:
                                    z["_ok_streak"] += 1
                                    if z["_ok_streak"] >= MISMATCH_STREAK:
                                        z["_bad_streak"] = 0
                                        z["issues"] = []
                                z["alarm"] = z["_bad_streak"] >= MISMATCH_STREAK

                            cached_detections = global_dets
                        except Exception as e:
                            self.log_alert(f"Zone YOLO error ({ch.title}): {e}")

                with ch.zones_lock:
                    zones_snapshot = list(ch.zones)
                for idx, z in enumerate(zones_snapshot):
                    x1, y1, x2, y2 = z["rect"]
                    color = ZONE_COLORS_BGR[(ch.zone_offset + idx) % len(ZONE_COLORS_BGR)]
                    if z.get("alarm"):
                        color = (0, 0, 255)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
                    label = (f"BOX {ch.zone_offset + idx + 1}: {z['name']}  "
                             f"conf={int(round(z['confidence']*100))}%  "
                             f"Qty={z['quantity']}")
                    cv2.putText(annotated, label, (x1, max(y1 - 12, 25)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                for d in cached_detections:
                    cid = d["class_id"]
                    color = _color_for_class(cid)
                    x1, y1, x2, y2 = d["box"]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
                    label = f"{d['class_name']} {d['conf']:.2f}"
                    cv2.putText(annotated, label, (x1 + 2, max(y1 - 4, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

                for z in zones_snapshot:
                    if not z.get("alarm"):
                        continue
                    for iss in z.get("issues", []):
                        x1, y1, x2, y2 = iss["box"]
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        cv2.putText(annotated, iss["text"], (x1, max(y1 - 6, 14)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            try:
                while True:
                    ch.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                ch.queue.put_nowait(
                    (annotated, cached_detections, cached_counts, cached_changed))
            except queue.Full:
                pass

        cap.release()

    # =================================================================
    # CANVAS MOUSE HANDLERS (per camera)
    # =================================================================
    def on_canvas_press(self, event, ch):
        if not ch.running:
            return
        ch.drag_start = (event.x, event.y)
        if ch.preview_item:
            ch.canvas.delete(ch.preview_item)
        ch.preview_item = ch.canvas.create_rectangle(
            event.x, event.y, event.x, event.y,
            outline="yellow", width=2, dash=(5, 3))

    def on_canvas_drag(self, event, ch):
        if ch.drag_start is None or not ch.preview_item:
            return
        x0, y0 = ch.drag_start
        ch.canvas.coords(ch.preview_item, x0, y0, event.x, event.y)

    def on_canvas_release(self, event, ch):
        if ch.drag_start is None:
            return
        x0, y0 = ch.drag_start
        ch.drag_start = None
        if ch.preview_item:
            ch.canvas.delete(ch.preview_item)
            ch.preview_item = None

        cx1, cy1 = min(x0, event.x), min(y0, event.y)
        cx2, cy2 = max(x0, event.x), max(y0, event.y)
        if cx2 - cx1 < 20 or cy2 - cy1 < 20:
            return

        sc = max(ch.disp_scale, 1e-6)
        fx1 = (cx1 - ch.disp_off_x) / sc
        fy1 = (cy1 - ch.disp_off_y) / sc
        fx2 = (cx2 - ch.disp_off_x) / sc
        fy2 = (cy2 - ch.disp_off_y) / sc

        fw, fh = ch.frame_size
        fx1 = max(0, min(fw - 1, int(fx1)))
        fy1 = max(0, min(fh - 1, int(fy1)))
        fx2 = max(0, min(fw, int(fx2)))
        fy2 = max(0, min(fh, int(fy2)))
        if fx2 - fx1 < 20 or fy2 - fy1 < 20:
            return

        if self.zone_mode_var.get() == "inspection":
            ch.roi = (fx1, fy1, fx2, fy2)
            ch.baseline_counts = None
            ch.roi_info_var.set(f"ROI: {fx2 - fx1} × {fy2 - fy1} px")
            self.status.set(f"{ch.title}: ROI set. Place expected items and click SET BASELINE.")
        else:
            if len(ch.zones) >= MAX_ZONES_PER_CAM:
                messagebox.showwarning(
                    "Max zones",
                    f"{ch.title}: maximum {MAX_ZONES_PER_CAM} zones per camera.")
                return
            new_rect = (fx1, fy1, fx2, fy2)
            with ch.zones_lock:
                existing = list(ch.zones)
            for z in existing:
                if _rectangles_overlap(new_rect, z["rect"]):
                    messagebox.showwarning(
                        "Overlapping Zones",
                        "New zone overlaps an existing zone on this camera. "
                        "Please draw a non-overlapping box.")
                    return
            if self._configure_zone(ch, new_rect):
                self.status.set(f"{ch.title}: zone added ({len(ch.zones)}/{MAX_ZONES_PER_CAM}).")

    # =================================================================
    # ROI / baseline (per camera)
    # =================================================================
    def clear_roi(self, ch):
        ch.roi = None
        ch.baseline_counts = None
        ch.roi_info_var.set("ROI: not set")
        ch.banner_var.set("Draw a box on the camera to begin inspection")
        ch.banner.configure(bg="#607d8b")
        ch.counts_var.set("")

    def set_baseline(self, ch):
        if ch.roi is None:
            messagebox.showwarning("Baseline", f"Draw an ROI on {ch.title} first.")
            return
        with ch.det_lock:
            counts = dict(ch.current_counts)
        ch.baseline_counts = counts
        if counts:
            names = ", ".join(f"{self.class_names.get(c, f'cls{c}')}:{v}"
                              for c, v in counts.items())
            self.log_alert(f"{ch.title}: baseline set: {names}")
            self.status.set(f"{ch.title}: baseline set ({sum(counts.values())} objects in ROI).")
        else:
            self.log_alert(f"{ch.title}: baseline set: empty ROI.")
            self.status.set(f"{ch.title}: baseline set (empty ROI — any object will be flagged).")
        ch._last_change_signature = None

    def clear_baseline(self, ch):
        ch.baseline_counts = None
        ch._last_change_signature = None
        ch.banner_var.set("Baseline cleared — baseline is not tracked")
        ch.banner.configure(bg="#607d8b")
        self.status.set(f"{ch.title}: baseline cleared.")

    # =================================================================
    # POLL CAMERA FRAMES (both cameras, every tick)
    # =================================================================
    def poll_camera_frame(self):
        for ch in self.channels:
            if not ch.running:
                continue
            latest = None
            try:
                while True:
                    latest = ch.queue.get_nowait()
            except queue.Empty:
                pass
            if latest is None:
                continue
            if isinstance(latest[0], str) and latest[0] == "ERROR":
                self.stop_camera(ch)
                messagebox.showerror("Camera", latest[1])
                continue
            annotated, detections, counts, changed = latest
            self.update_canvas_image(ch, annotated)
            self.update_detection_panel(ch, detections, counts, changed)
        self._refresh_zone_labels()
        self.root.after(CAM_POLL_MS, self.poll_camera_frame)

    def _refresh_zone_labels(self):
        total_qty = 0
        for ch in self.channels:
            with ch.zones_lock:
                zones_snapshot = list(ch.zones)
            for idx, z in enumerate(zones_snapshot):
                box_no = ch.zone_offset + idx + 1
                lbl = z.get("_qty_lbl")
                try:
                    if lbl is not None and lbl.winfo_exists():
                        lbl.configure(text=f"Qty: {z['quantity']}")
                except Exception:
                    pass
                total_qty += z["quantity"]

                st = z.get("_status_lbl")
                try:
                    if st is not None and st.winfo_exists():
                        if z.get("alarm") and z.get("issues"):
                            n_c = sum(1 for i in z["issues"] if i["kind"] == "CLASS")
                            n_s = sum(1 for i in z["issues"] if i["kind"] == "SIZE")
                            bits = []
                            if n_c: bits.append(f"{n_c} wrong item")
                            if n_s: bits.append(f"{n_s} wrong size")
                            st.configure(text="⚠ " + ", ".join(bits), foreground="#b71c1c")
                        else:
                            st.configure(text="✓ OK", foreground="#1b5e20")
                except Exception:
                    pass

                if z.get("alarm") and not z.get("_alarm_reported"):
                    z["_alarm_reported"] = True
                    detail = "; ".join(sorted({i["text"] for i in z.get("issues", [])}))
                    msg = f"BOX {box_no} ({z['name']}, {ch.title}): {detail}"
                    self.log_alert("⚠ " + msg)
                    self.status.set("⚠ " + msg)
                    self._beep()
                    now = time.time()
                    if now - z.get("_last_alarm_mail", 0.0) >= ALERT_COOLDOWN_S:
                        z["_last_alarm_mail"] = now
                        threading.Thread(
                            target=self.send_email_alert,
                            args=([], "MISMATCH",
                                  msg + "\n\nPlease check the box and remove the wrong item(s).\n"),
                            daemon=True).start()
                elif not z.get("alarm") and z.get("_alarm_reported"):
                    z["_alarm_reported"] = False
                    self.log_alert(f"BOX {box_no} ({z['name']}): wrong item cleared ✓")
        self.zone_total_qty_var.set(f"{total_qty} pcs")

    def update_canvas_image(self, ch, frame):
        cw = max(ch.canvas.winfo_width(), 10)
        chh = max(ch.canvas.winfo_height(), 10)
        if cw <= 1 or chh <= 1:
            return
        fh, fw = frame.shape[:2]
        scale = min(cw / fw, chh / fh)
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
        ox, oy = (cw - nw) // 2, (chh - nh) // 2
        resized = cv2.resize(frame, (nw, nh))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        ch.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        if ch.image_item is None:
            ch.image_item = ch.canvas.create_image(ox, oy, anchor="nw", image=ch.photo)
        else:
            ch.canvas.itemconfig(ch.image_item, image=ch.photo)
            ch.canvas.coords(ch.image_item, ox, oy)
        ch.disp_scale = scale
        ch.disp_off_x = ox
        ch.disp_off_y = oy

    def update_detection_panel(self, ch, detections, counts, changed_classes):
        base = ch.baseline_counts
        total_now = sum(counts.values())
        total_base = sum(base.values()) if base else 0

        if self.zone_mode_var.get() == "zones":
            with ch.zones_lock:
                bad = [z for z in ch.zones if z.get("alarm")]
            if bad:
                parts = []
                for z in bad:
                    kinds = sorted({i["kind"] for i in z.get("issues", [])}) or ["?"]
                    parts.append(f"{z['name']} ({'/'.join(kinds)})")
                ch.banner_var.set("⚠ WRONG ITEM IN BOX: " + ", ".join(parts))
                ch.banner.configure(bg="#b71c1c")
            else:
                ch.banner_var.set("ZONE MODE — quantity counted live from camera")
                ch.banner.configure(bg="#173d63")
            ch.counts_var.set("")
            return

        if base is None:
            ch.banner_var.set("Baseline not set — draw ROI, place items, click SET BASELINE")
            ch.banner.configure(bg="#607d8b")
        elif changed_classes:
            diff_txt = []
            for cid in changed_classes:
                cur = counts.get(cid, 0)
                b = base.get(cid, 0)
                nm = self.class_names.get(cid, f"cls{cid}")
                diff_txt.append(f"{cur - b:+d} {nm}")
            ch.banner_var.set("⚠ CHANGED: " + ", ".join(diff_txt))
            ch.banner.configure(bg="#b71c1c")
            sig = tuple(sorted((c, counts.get(c, 0)) for c in set(base) | set(counts)))
            if sig != ch._last_change_signature:
                ch._last_change_signature = sig
                self.log_alert(f"{ch.title}: vision change — {', '.join(diff_txt)}")
        else:
            ch.banner_var.set("✓ MATCH — contents of ROI unchanged")
            ch.banner.configure(bg="#1b5e20")
            ch._last_change_signature = None

        lines = []
        for cid in sorted(set(base or {}) | set(counts)):
            nm = self.class_names.get(cid, f"cls{cid}")
            cur = counts.get(cid, 0)
            b = base.get(cid, 0) if base is not None else "-"
            marker = " ←" if base is not None and cur != b else ""
            lines.append(f"  {nm}: {cur} / {b}{marker}")
        if not lines:
            lines.append("  (no objects detected)")
        lines.append(f"  Total: {total_now} / {total_base if base is not None else '-'}")
        ch.counts_var.set("\n".join(lines))

    # =================================================================
    # INVENTORY (weighing) — unchanged
    # =================================================================
    def save_inventory(self):
        if self.save_config():
            self.status.set("Inventory settings saved.")
            self.refresh_inventory()
            self.update_grand_totals()
            self.check_alerts()

    def refresh_inventory(self):
        for it in self.tree.get_children():
            self.tree.delete(it)
        for i in range(4):
            self._insert_inventory_row(i)
        self.update_grand_totals()
        self.check_alerts()

    def _is_low(self, i):
        tracked = bool(self.unit_weight_vars[i].get()) or self.total_quantities[i] > 0
        return tracked and self.total_quantities[i] < self.low_stock_thresholds[i]

    def _row_values(self, i):
        name = self.item_vars[i].get()
        unit = self.unit_vars[i].get()
        try:
            uw = float(self.unit_weight_vars[i].get())
            if uw <= 0:
                raise ValueError
            live_qty = int(round(self.weights[i] / uw))
        except ValueError:
            uw = 0
            live_qty = 0
        if self.weights[i] <= 0:
            live_qty = 0
        self.quantity_vars[i].set(str(max(0, live_qty)))
        return (f"Machine {i+1}", name, unit,
                f"{uw:.6f}" if uw else "Not set",
                f"{self.weights[i]:.2f}", max(0, live_qty),
                f"{self.total_weights[i]:.2f}", self.total_quantities[i],
                self.low_stock_thresholds[i],
                "LOW" if self._is_low(i) else "OK")

    def _insert_inventory_row(self, i):
        tag = "low" if self._is_low(i) else "ok"
        self.tree.insert("", "end", values=self._row_values(i), tags=(tag,))

    def update_inventory_row(self, i):
        ch = self.tree.get_children()
        if i < len(ch):
            tag = "low" if self._is_low(i) else "ok"
            self.tree.item(ch[i], values=self._row_values(i), tags=(tag,))

    def update_grand_totals(self):
        self.grand_weight_var.set(f"{sum(self.total_weights) / 1000:.3f} kg")
        self.grand_quantity_var.set(f"{sum(self.total_quantities)} items")

    def update_alert_banner(self):
        lows = [i for i in range(4) if self._is_low(i)]
        if lows:
            names = ", ".join(
                f"M{i+1} ({self.item_vars[i].get()}: "
                f"{self.total_quantities[i]}/{self.low_stock_thresholds[i]})" for i in lows)
            self.alert_banner_var.set(f"⚠ LOW STOCK: {names}")
            self.alert_banner_label.configure(background="#b71c1c")
        else:
            self.alert_banner_var.set("✓ All stock levels OK")
            self.alert_banner_label.configure(background="#1b5e20")

    def check_alerts(self):
        triggered = []
        for i in range(4):
            low = self._is_low(i)
            if low and not self.alert_active[i]:
                self.alert_active[i] = True
                triggered.append(i)
                self.log_alert(f"LOW STOCK: Machine {i+1} — {self.item_vars[i].get()} "
                               f"({self.total_quantities[i]} < {self.low_stock_thresholds[i]})")
            elif not low:
                self.alert_active[i] = False
        self.update_alert_banner()
        for i in range(4):
            self.update_inventory_row(i)
        if triggered:
            threading.Thread(target=self.send_email_alert,
                             args=(triggered,), daemon=True).start()

    def calibrate_unit_weight(self, n):
        i = n - 1
        if not self.stable[i]:
            messagebox.showwarning("Not stable",
                f"Machine {n} is still stabilizing ({self.progress[i]}%).")
            return
        live_wt = self.weights[i]
        if live_wt <= 0:
            messagebox.showinfo("Empty platform",
                f"Place the sample batch on Machine {n} first.")
            return
        qty = simpledialog.askinteger(
            f"Calibrate Machine {n}",
            f"Live weight detected: {live_wt:.2f} g\n\n"
            "How many pieces are on the platform right now?",
            minvalue=1, parent=self.root)
        if qty is None:
            return
        unit_wt = live_wt / qty
        self.unit_weight_vars[i].set(f"{unit_wt:.6f}")
        self.reference_weight[i] = live_wt
        self.reference_qty[i]    = 0
        self._last_stable_wt[i]  = live_wt
        self._last_settle[i]     = time.time()
        self._pending_delta[i]   = None
        self.delta_banner_vars[i].set("")
        self.save_config()
        self.update_inventory_row(i)
        self.log_alert(f"Machine {n}: unit weight calibrated to {unit_wt:.6f} g "
                       f"({qty} pcs from {live_wt:.2f} g sample).")
        self.status.set(f"Machine {n}: unit weight = {unit_wt:.6f} g/pc.")

    def _check_live_delta(self, i):
        uw_str = self.unit_weight_vars[i].get().strip()
        if not uw_str:
            return
        try:
            unit_wt = float(uw_str)
            if unit_wt <= 0:
                return
        except ValueError:
            return
        if not self.stable[i]:
            self._last_settle[i] = time.time()
            return
        live_wt = self.weights[i]
        if abs(live_wt - self._last_stable_wt[i]) > SETTLE_EPS_G:
            self._last_stable_wt[i] = live_wt
            self._last_settle[i]    = time.time()
            return
        if time.time() - self._last_settle[i] < SETTLE_SECONDS:
            return

        delta_wt = live_wt - self.reference_weight[i]
        delta_pcs = int(round(delta_wt / unit_wt))
        if delta_pcs == 0:
            self.delta_banner_vars[i].set("")
            self._pending_delta[i] = None
            return
        if self._pending_delta[i] and \
           self._pending_delta[i]["pcs"] == delta_pcs:
            return
        if self.auto_commit_var.get():
            self._commit_delta(i, delta_pcs, live_wt)
        else:
            self._pending_delta[i] = {"pcs": delta_pcs, "wt": live_wt}
            sign = "➕" if delta_pcs > 0 else "➖"
            self.delta_banner_vars[i].set(
                f"{sign} Detected {delta_pcs:+d} pcs ({delta_wt:+.2f} g)")
            self.log_alert(f"M{i+1} pending delta: {delta_pcs:+d} pcs "
                           f"({delta_wt:+.2f} g) — confirm or ignore.")

    def _commit_delta(self, i, delta_pcs, live_wt):
        try:
            unit_wt = float(self.unit_weight_vars[i].get())
        except (ValueError, TypeError):
            unit_wt = 0.0
        self.total_quantities[i] += delta_pcs
        self.total_quantities[i] = max(0, self.total_quantities[i])
        self.total_weights[i] += delta_pcs * unit_wt
        self.total_weights[i] = max(0.0, self.total_weights[i])
        action = "AUTO_ADD" if delta_pcs > 0 else "AUTO_USE"
        self._append_csv(i, action, delta_pcs, delta_pcs * unit_wt)
        self.reference_weight[i] = live_wt
        self.reference_qty[i]    = self.total_quantities[i]
        self._pending_delta[i]   = None
        self.delta_banner_vars[i].set("")
        self._last_settle[i]     = time.time()
        self.save_config()
        self.update_inventory_row(i)
        self.update_grand_totals()
        self.check_alerts()
        self.log_alert(f"Machine {i+1}: committed {delta_pcs:+d} pcs "
                       f"→ total {self.total_quantities[i]} pcs.")

    def confirm_delta(self, n):
        i = n - 1
        pd = self._pending_delta[i]
        if not pd:
            return
        self._commit_delta(i, pd["pcs"], pd["wt"])

    def ignore_delta(self, n):
        i = n - 1
        pd = self._pending_delta[i]
        if not pd:
            return
        self.reference_weight[i] = pd["wt"]
        self.reference_qty[i]    = self.total_quantities[i]
        self._pending_delta[i]   = None
        self.delta_banner_vars[i].set("")
        self._last_settle[i]     = time.time()
        self.log_alert(f"Machine {n}: delta ignored, reference re-baselined.")

    def add_to_stock(self, n):
        i = n - 1
        if not self.stable[i]:
            messagebox.showwarning("Not stable yet",
                                   f"Machine {n}: still stabilizing ({self.progress[i]}%).")
            return
        live_weight = self.weights[i]
        if live_weight <= 0:
            messagebox.showinfo("Nothing to add", f"Machine {n} is empty.")
            return
        current_item = self.item_vars[i].get()
        try:
            unit_wt = float(self.unit_weight_vars[i].get())
            if unit_wt <= 0: raise ValueError
        except ValueError:
            messagebox.showerror("Unit Weight Missing",
                                 f"Machine {n} does not have a valid Unit Weight set.\n\n"
                                 "Click 'CALIBRATE UNIT WT' first, or type the weight of ONE "
                                 "item in the 'Unit Wt g' box and click 'SAVE INVENTORY'.")
            return
        auto_qty = int(round(live_weight / unit_wt))
        if auto_qty <= 0:
            messagebox.showerror("Quantity Error",
                                 f"The weight ({live_weight}g) is too low compared to the "
                                 f"Unit Weight ({unit_wt}g).")
            return
        if not messagebox.askyesno("Confirm Stock Addition",
                                   f"Machine {n}: {current_item}\n\n"
                                   f"Live Weight: {live_weight:.2f} g\n"
                                   f"Unit Weight: {unit_wt} g\n"
                                   f"----------------------------\n"
                                   f"Detected Quantity: {auto_qty} items\n\n"
                                   "Do you want to add these to your total stock?"):
            return
        self.total_weights[i] += live_weight
        self.total_quantities[i] += auto_qty
        self.reference_weight[i] = live_weight
        self.reference_qty[i]    = self.total_quantities[i]
        self._pending_delta[i]   = None
        self.delta_banner_vars[i].set("")
        self._last_settle[i]     = time.time()
        self._append_csv(i, "ADD", auto_qty, live_weight)
        self.save_config()
        self.update_inventory_row(i)
        self.update_grand_totals()
        self.check_alerts()
        self.status.set(f"Machine {n}: Added {auto_qty} pcs (+{live_weight:.2f} g) → total "
                        f"{self.total_quantities[i]} pcs.")

    def use_item(self, n):
        i = n - 1
        if self.total_quantities[i] <= 0:
            messagebox.showinfo("No stock", f"Machine {n} has no stock."); return
        qty = simpledialog.askinteger(f"Use Item — Machine {n}",
                                      f"Current stock: {self.total_quantities[i]} pcs\nQuantity used:",
                                      minvalue=1, maxvalue=self.total_quantities[i],
                                      initialvalue=1, parent=self.root)
        if qty is None:
            return
        try:
            uw = float(self.unit_weight_vars[i].get())
        except (ValueError, TypeError):
            uw = 0.0
        self.total_quantities[i] -= qty
        self.total_weights[i] = max(0.0, self.total_weights[i] - qty * uw)
        self._append_csv(i, "USE", -qty, -(qty * uw))
        self.save_config()
        self.update_inventory_row(i)
        self.update_grand_totals()
        self.check_alerts()
        self.status.set(f"Machine {n}: used {qty} pcs → remaining {self.total_quantities[i]} pcs.")

    def reset_stock(self, n):
        i = n - 1
        if messagebox.askyesno("Reset Stock",
                               f"Reset accumulated total for Machine {n}?\n"
                               f"Current: {self.total_weights[i]:.2f} g / {self.total_quantities[i]} pcs"):
            self._append_csv(i, "RESET",
                             -self.total_quantities[i],
                             -self.total_weights[i])
            self.total_weights[i] = 0.0
            self.total_quantities[i] = 0
            self.alert_active[i] = False
            self.reference_weight[i] = self.weights[i]
            self.reference_qty[i]    = 0
            self._pending_delta[i]   = None
            self.delta_banner_vars[i].set("")
            self._last_settle[i]     = time.time()
            self.save_config()
            self.update_inventory_row(i)
            self.update_grand_totals()
            self.check_alerts()

    def reset_all_stock(self):
        if messagebox.askyesno("Reset All Stock", "Reset accumulated totals for ALL machines?"):
            for i in range(4):
                if self.total_quantities[i] or self.total_weights[i]:
                    self._append_csv(i, "RESET_ALL",
                                     -self.total_quantities[i],
                                     -self.total_weights[i])
                self.total_weights[i] = 0.0
                self.total_quantities[i] = 0
                self.alert_active[i] = False
                self.reference_weight[i] = self.weights[i]
                self.reference_qty[i]    = 0
                self._pending_delta[i]   = None
                self.delta_banner_vars[i].set("")
                self._last_settle[i]     = time.time()
            self.save_config()
            self.refresh_inventory()

    # =================================================================
    # EMAIL
    # =================================================================
    def save_email_settings(self):
        self.save_config()
        self.log_alert("Email settings saved.")
        self.status.set("Email settings saved.")

    def test_email(self):
        self.save_config()
        threading.Thread(target=self.send_email_alert, args=([], "TEST"), daemon=True).start()

    def send_email_alert(self, indices, mode="ALERT", extra=""):
        if not HAS_EMAIL:
            self.log_alert("Email module unavailable (stdlib smtplib missing)."); return
        cfg = self.email_cfg
        if not cfg.get("enabled"):
            if mode == "TEST":
                self.log_alert("Cannot test — email alerts are disabled.")
            return
        if not cfg.get("smtp_host") or not cfg.get("to_addrs"):
            self.log_alert("Email not configured (host / recipient missing).")
            return
        try:
            if mode == "TEST":
                subject = "NEXUSTEKFUSION — Test Email"
                body = ("This is a test email from NEXUSTEKFUSION.\n\n"
                        "If you can read this, your SMTP settings work.\n")
            elif mode == "MISMATCH":
                subject = "NEXUSTEKFUSION — WRONG ITEM IN BOX"
                body = extra
            else:
                subject = "NEXUSTEKFUSION — LOW STOCK ALERT"
                body = "The following items have fallen below their LOW STOCK limit:\n\n"
                for i in indices:
                    body += (f"Machine {i+1}: {self.item_vars[i].get()}\n"
                             f"  Remaining: {self.total_quantities[i]} {self.unit_vars[i].get()}\n"
                             f"  Low limit: {self.low_stock_thresholds[i]}\n"
                             f"  Total weight: {self.total_weights[i]:.2f} g\n\n")
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = cfg.get("from_addr") or cfg.get("username")
            msg["To"] = cfg.get("to_addrs")
            msg.set_content(body)

            ctx = ssl.create_default_context()
            host = cfg["smtp_host"]
            port = int(cfg.get("smtp_port") or 587)
            if cfg.get("use_tls"):
                with smtplib.SMTP(host, port, timeout=15) as s:
                    s.starttls(context=ctx)
                    if cfg.get("username"):
                        s.login(cfg["username"], cfg["password"])
                    s.send_message(msg)
            else:
                with smtplib.SMTP_SSL(host, port, timeout=15, context=ctx) as s:
                    if cfg.get("username"):
                        s.login(cfg["username"], cfg["password"])
                    s.send_message(msg)
            self.log_alert(f"Email sent ({mode}) to {cfg['to_addrs']}")
        except Exception as e:
            self.log_alert(f"Email failed: {e}")

    # =================================================================
    # RX PARSER
    # =================================================================
    def process_rx(self):
        try:
            while True:
                line = self.rx.get_nowait()
                self.write_log(line)

                if line.startswith("MACHINE "):
                    m = re.match(r"MACHINE\s+(\d+):\s*(-?[\d.]+)\s*g(?:,(\w+))?(?:,(\d+))?", line)
                    if m:
                        i = int(m.group(1)) - 1
                        if 0 <= i < 4:
                            raw = float(m.group(2))
                            if raw < 0:
                                raw = 0.0
                            if abs(raw) < 0.01:
                                raw = 0.0
                            filtered, stable, prog = self.filters[i].update(raw)
                            if abs(filtered) < 0.005:
                                filtered = 0.0
                            self.weights[i] = filtered
                            self.stable[i] = stable
                            self.progress[i] = prog
                            self.weight_vars[i].set(f"{filtered / 1000:.3f} kg")
                            if not stable:
                                self.state_vars[i].set(f"STABILIZING {prog}%")
                            elif filtered != 0:
                                self.state_vars[i].set("LOADED ✓")
                            else:
                                self.state_vars[i].set("ZERO / EMPTY ✓")
                            total_s = f"{sum(self.weights) / 1000:.3f} kg"
                            if total_s != self._last_total_s:
                                self._last_total_s = total_s
                                self.total_var.set(total_s)
                            self.update_inventory_row(i)
                            self._check_live_delta(i)
                elif line.startswith("EVENT,ESP32_READY"):
                    self.status.set("ESP32 ready. Saved calibration loaded.")
                elif line.startswith("EVENT,SPAN_WAITING"):
                    ch = line.split(",")[-1]
                    self.status.set(f"Machine {ch}: taking 20-second calibration average…")
                elif line.startswith("EVENT,SPAN_PROGRESS"):
                    parts = line.split(",")
                    if len(parts) >= 4:
                        self.status.set(f"Machine {parts[1]} calibration: averaging {parts[2]}% "
                                        f"({parts[3]}s elapsed)…")
                elif line.startswith("EVENT,SPAN_ZERO_READY"):
                    if self.pending_calibration:
                        n, kg = self.pending_calibration
                        if messagebox.askokcancel(
                            "Place Reference Weight",
                            f"Machine {n} baseline captured.\n\n"
                            f"Place exactly {kg:g} kg on the platform, then click OK.\n"
                            f"One 20-second average will be taken and saved."):
                            self.send(f"SPAN_SET,{n},{kg * 1000:.3f}")
                        self.pending_calibration = None
                elif line.startswith("EVENT,SPAN_SAVED"):
                    messagebox.showinfo("Calibration Saved",
                                        "Span calibration saved and applied.")
                    self.status.set("Calibration saved in ESP32 memory.")
                elif line.startswith("EVENT,TARE_SAVED"):
                    self.status.set("Tare offset saved.")
                elif line.startswith("EVENT,TARE_DONE"):
                    ch = line.split(",")[-1]
                    self.status.set(f"Machine {ch} tare complete.")
                elif line.startswith("EVENT,THRESHOLD_SAVED"):
                    parts = line.split(",")
                    if len(parts) >= 4:
                        self.status.set(f"Machine {parts[2]} threshold = {parts[3]} g (saved).")
                elif line.startswith("SELFTEST,"):
                    self.log_alert(f"ESP32 {line}")
                elif line.startswith("HEALTH,"):
                    pass
                elif line.startswith("DIAG,"):
                    self.write_log(line)
                elif line.startswith("ERROR,"):
                    self.status.set(line)
                    self.log_alert(f"ESP32 {line}")
        except queue.Empty:
            pass
        self.root.after(RX_POLL_MS, self.process_rx)

    # =================================================================
    def close(self):
        for ch in self.channels:
            if ch.running:
                self.stop_camera(ch)
        self.disconnect()
        self.root.destroy()


# =====================================================================
if __name__ == "__main__":
    if not (HAS_CV and HAS_PIL):
        print("[WARN] opencv-python / pillow missing — vision will be disabled.")
    if not HAS_YOLO:
        print("[WARN] ultralytics missing — YOLO detection will be disabled.")
    if not HAS_SERIAL:
        print("[WARN] pyserial missing — weighing side disabled.")
    root = tk.Tk()
    UnifiedApp(root)
    root.mainloop()