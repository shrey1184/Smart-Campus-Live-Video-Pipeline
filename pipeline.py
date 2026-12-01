"""Smart Campus room monitor - live pipeline for a webcam, RTSP URL or video file.

Usage:
    python pipeline.py --source clips/test1.mp4
    python pipeline.py --source 0                      # webcam
    python pipeline.py --source rtsp://user:pass@host/stream

Keys:  d = redraw door (resets counts)   c = recalibrate blur baseline
       r = reset counts                  q = quit
Door setup: click door end 1, door end 2, then a point INSIDE the room.
            Press m to use a default vertical line in the middle (handy for a webcam).
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
import argparse
import csv
import json
import os
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

CFG = dict(
    MODEL="yolo26n-pose.pt", FALLBACK_MODEL="yolo11n-pose.pt", IMGSZ=640,
    TARGET_FPS=8,          # frames analysed per second
    MAX_WIDTH=1280,
    PERSON_CONF=0.35,
    MOTION_RATIO=0.01,     # share of changed pixels = motion
    HIGH_MOTION=0.15,
    BLUR_RATIO=0.40,       # blurry if below this share of baseline sharpness
    BLUR_THRESHOLD=None,   # set a number if the stream starts blurry
    DARK_LEVEL=50,
    REID_THRESHOLD=0.70,   # clothing-colour match for returning people
    EMPTY_SECONDS=10, LIGHT_LEVEL=110, LIGHT_SECONDS=30,
    BASELINE_SECONDS=3,
)
WIN = "Smart Campus"


# --------------------------------------------------------------------------
# Capture: a background thread that keeps only the newest frame
# --------------------------------------------------------------------------
class LatestFrame:
    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open {src}")
        self.is_file = isinstance(src, str) and "://" not in src
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 0
        self.src_fps = fps if fps > 1 else 30
        self.delay = 1 / self.src_fps if self.is_file else 0
        self.frame, self.seq, self.t, self.done = None, 0, 0.0, False
        self.lock = threading.Lock()
        self.paused = False
        self.first = None
        self.t0 = time.monotonic()
        if self.is_file:                      # first frame for door setup
            ok, self.first = self.cap.read()
            if not ok:
                raise RuntimeError(f"No frames in {src}")
            self.frame, self.seq = self.first, 1

    def start(self):
        self.t0 = time.monotonic()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        n = self.seq                          # frames read so far
        due = time.monotonic()
        while True:
            if self.paused:                   # used only for files
                time.sleep(0.05)
                due = time.monotonic()
                continue
            ok, f = self.cap.read()
            if not ok:
                break
            n += 1
            # file: time in the video; live: wall-clock time
            t = n / self.src_fps if self.is_file else time.monotonic() - self.t0
            with self.lock:
                self.frame, self.seq, self.t = f, self.seq + 1, t
            if self.delay:                    # play a file at its real speed
                due += self.delay
                time.sleep(max(0, due - time.monotonic()))
        self.done = True

    def read(self):
        with self.lock:
            return self.seq, self.frame, self.t

    def release(self):
        self.cap.release()


def resize(frame):
    h, w = frame.shape[:2]
    if w <= CFG["MAX_WIDTH"]:
        return frame
    return cv2.resize(frame, (CFG["MAX_WIDTH"], int(h * CFG["MAX_WIDTH"] / w)))


# --------------------------------------------------------------------------
# Door setup with mouse clicks
# --------------------------------------------------------------------------
def pick_door(frame):
    """Return (door_a, door_b, inside) or None if the user quits."""
    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 3:
            pts.append((x, y))

    cv2.setMouseCallback(WIN, on_mouse)
    h, w = frame.shape[:2]
    prompts = ["Click door end 1", "Click door end 2",
               "Click a point INSIDE the room", "Done"]
    result = None
    while True:
        img = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(img, p, 7, (0, 255, 0) if i == 2 else (0, 255, 255), -1)
        if len(pts) >= 2:
            cv2.line(img, pts[0], pts[1], (0, 255, 255), 3)
        cv2.rectangle(img, (0, 0), (w, 34), (0, 0, 0), -1)
        cv2.putText(img, f"{prompts[len(pts)]}   (m = default middle line, q = quit)",
                    (8, 24), 0, 0.65, (255, 255, 255), 2)
        cv2.imshow(WIN, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("m"):
            result = ((w // 2, 0), (w // 2, h - 1), (3 * w // 4, h // 2))
            break
        if len(pts) == 3:
            cv2.waitKey(400)
            result = tuple(pts)
            break
    cv2.setMouseCallback(WIN, lambda *a: None)
    return result


# --------------------------------------------------------------------------
# Detection logic
# --------------------------------------------------------------------------
def crossing(p, a, b, inside, prev_zone, margin=15, prev_p=None):
    """Return (zone, event) for a foot point p against door line a-b."""
    p, a, b, inside = (np.array(v, float) for v in (p, a, b, inside))
    d = b - a
    cross = lambda v: d[0] * v[1] - d[1] * v[0]
    dist = cross(p - a) / np.linalg.norm(d) * np.sign(cross(inside - a))
    if abs(dist) < margin:                      # dead band against jitter
        return prev_zone, None
    zone = "in" if dist > 0 else "out"
    along = np.dot(p - a, d) / np.dot(d, d)
    if prev_p is not None:          # where did the walked path cut the door line?
        q = np.array(prev_p, float)
        s0, s1 = cross(q - a), cross(p - a)
        if s0 != s1:
            hit = q + (p - q) * (s0 / (s0 - s1))
            along = np.dot(hit - a, d) / np.dot(d, d)
    event = None
    if prev_zone and zone != prev_zone and -0.15 <= along <= 1.15:
        event = "ENTRY" if zone == "in" else "EXIT"
    return zone, event


def posture(k, min_conf=0.5):
    """k: 17x3 COCO keypoints. None means it cannot tell."""
    for sh, hip, knee, ankle in ((5, 11, 13, 15), (6, 12, 14, 16)):
        if min(k[sh][2], k[hip][2], k[knee][2]) < min_conf:
            continue
        torso = np.linalg.norm(k[sh][:2] - k[hip][:2]) + 1e-6
        dx, dy = k[knee][:2] - k[hip][:2]
        if dy / torso < 0.5:
            if abs(dx) / torso > 0.6:           # thigh runs sideways: seated
                return "seated"
            return None                         # short thigh: cannot tell
        if k[ankle][2] >= min_conf:
            u, v = k[hip][:2] - k[knee][:2], k[ankle][:2] - k[knee][:2]
            c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
            if np.degrees(np.arccos(np.clip(c, -1, 1))) < 130:   # bent knee
                return "seated"
        return "standing"
    return None


def signature(frame, box):
    """Clothing colour histogram of the middle of a person box."""
    x1, y1, x2, y2 = map(int, box)
    w, h = x2 - x1, y2 - y1
    crop = frame[max(0, y1 + int(.2 * h)):max(0, y1 + int(.8 * h)),
                 max(0, x1 + int(.2 * w)):max(0, x2 - int(.2 * w))]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def frame_checks(frame, prev):
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(cv2.resize(frame, (640, int(h * 640 / w))), cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    soft = cv2.GaussianBlur(gray, (21, 21), 0)
    changed = 0.0 if prev is None else float((cv2.absdiff(prev, soft) > 25).mean())
    return sharpness, changed, float(gray.mean()), soft


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0


class RoomMonitor:
    """All counting state. t is the stream time in seconds."""

    def __init__(self, cfg, a, b, inside, t0=0.0):
        self.cfg, self.a, self.b, self.inside = cfg, a, b, inside
        self.t0 = self.blur_t0 = t0             # start of the baseline windows
        self.tracks, self.outside, self.events = {}, [], []
        self.paths = {}
        self.entries = self.exits = self.unique = 0
        self.prev_soft, self.base_sharp, self.base_visible = None, [], []
        self.baseline, self.initial = cfg["BLUR_THRESHOLD"], None
        self.recent = deque()                   # (t, visible count)
        self.zero_since = self.lit_since = self.mismatch_since = self.blur_since = None
        self.banner = None                      # (text, colour, wall-clock time)

    def recalibrate_blur(self, t):
        self.blur_t0, self.base_sharp = t, []
        if self.cfg["BLUR_THRESHOLD"] is None:
            self.baseline = None

    def _track(self, tid, point, t, current_ids, width):
        if tid not in self.tracks:
            # ID handover: a new ID close to one that just vanished
            lost = [(np.linalg.norm(np.subtract(point, s["point"])), k)
                    for k, s in self.tracks.items()
                    if k not in current_ids and t - s["seen"] <= 2]
            near = min(lost, default=None)
            if near and near[0] < 0.08 * width:
                self.tracks[tid] = self.tracks.pop(near[1])
            else:
                self.tracks[tid] = dict(zone=None, poses=deque(maxlen=15), sig=None,
                                        last_event=-99, history=deque(),
                                        point=point, seen=t)
        s = self.tracks[tid]
        s["point"], s["seen"] = point, t
        s["history"].append((t, point))
        while t - s["history"][0][0] > 1:
            s["history"].popleft()
        return s

    def _event(self, kind, s, tid, t):
        s["last_event"] = t
        note, match = "", None
        if s["sig"] is not None:
            scores = [(cv2.compareHist(s["sig"], o["sig"], cv2.HISTCMP_CORREL), i)
                      for i, o in enumerate(self.outside)]
            best = max(scores, default=None)
            if best and best[0] >= self.cfg["REID_THRESHOLD"]:
                match = best[1]
        if kind == "ENTRY":
            self.entries += 1
            if match is not None:
                seen_before = self.outside.pop(match)["counted"]
                if seen_before:
                    note = "returning person"
                else:                           # was inside at start, first entry
                    self.unique += 1
            else:
                self.unique += 1
            s["counted"] = True
        else:
            self.exits += 1
            if s["sig"] is not None:
                self.outside.append(dict(sig=s["sig"], counted=s.get("counted", False)))
        self.events.append(dict(time_s=round(t, 2), event=kind, track_id=tid, note=note))
        label = "Entry detected" if kind == "ENTRY" else "Exit detected"
        self.banner = (f"{label} (ID {tid})",
                       (0, 200, 0) if kind == "ENTRY" else (0, 120, 255), time.monotonic())
        print(f"[{t:7.2f}s] {label} (ID {tid}) {note}", flush=True)

    def update(self, frame, t, ids, boxes, confs, kpts):
        cfg, width = self.cfg, frame.shape[1]
        margin = max(8, 0.015 * width)
        sharp, changed, bright, self.prev_soft = frame_checks(frame, self.prev_soft)
        in_baseline = (t - self.t0) < cfg["BASELINE_SECONDS"]
        in_blur_base = (t - self.blur_t0) < cfg["BASELINE_SECONDS"]
        if cfg["BLUR_THRESHOLD"] is None:
            if in_blur_base:
                self.base_sharp.append(sharp)
            if self.base_sharp:
                self.baseline = cfg["BLUR_RATIO"] * float(np.median(self.base_sharp))
        blurry = self.baseline is not None and sharp < self.baseline
        dark = bright < cfg["DARK_LEVEL"]
        shaking = changed > cfg["HIGH_MOTION"]
        good = not (blurry or dark or shaking)

        current, people, visible = set(ids), [], 0
        for i, (tid, box, conf, k) in enumerate(zip(ids, boxes, confs, kpts)):
            foot = (float(box[0] + box[2]) / 2, float(box[3]))
            s = self._track(tid, foot, t, current, width)
            overlapped = any(iou(box, other) > 0.3
                             for j, other in enumerate(boxes) if j != i)
            if conf >= cfg["PERSON_CONF"] and not overlapped and good:
                sig = signature(frame, box)
                if sig is not None:
                    s["sig"] = sig
            s["zone"], event = crossing(foot, self.a, self.b, self.inside, s["zone"],
                                        margin, s.get("anchor"))
            dx, dy = np.subtract(self.b, self.a)
            fx, fy = np.subtract(foot, self.a)
            if abs(dx * fy - dy * fx) / np.hypot(dx, dy) >= margin:
                s["anchor"] = foot              # last point clearly on one side
            self.paths.setdefault(tid, []).append((int(foot[0]), int(foot[1])))
            if event and t - s["last_event"] > 1:
                self._event(event, s, tid, t)
            if conf < cfg["PERSON_CONF"]:
                continue
            if good:                            # hold posture during bad frames
                s["poses"].append(posture(k))
            votes = Counter(p for p in s["poses"] if p)
            state = votes.most_common(1)[0][0] if votes else "unknown"
            moved = np.linalg.norm(np.subtract(foot, s["history"][0][1]))
            if good and moved > 0.06 * width:   # clearly walking
                state = "standing"
            if s["zone"] != "out":
                visible += 1
                people.append(dict(id=tid, box=box, state=state, overlapped=overlapped))

        self.recent.append((t, visible))
        while t - self.recent[0][0] > 2:
            self.recent.popleft()
        present = int(round(float(np.median([n for _, n in self.recent]))))

        if in_baseline:
            self.base_visible.append(visible)
        if self.base_visible and in_baseline:
            start = int(round(float(np.median(self.base_visible))))
            self.initial = max(0, start - self.entries + self.exits)
        door_count = max(0, (self.initial or 0) + self.entries - self.exits)

        if door_count != present:
            self.mismatch_since = t if self.mismatch_since is None else self.mismatch_since
        else:
            self.mismatch_since = None
        mismatch = self.mismatch_since is not None and t - self.mismatch_since > 10

        if present == 0 and door_count == 0 and good:
            self.zero_since = t if self.zero_since is None else self.zero_since
        else:
            self.zero_since = None
        if present > 0:
            occupancy = "Occupied"
        elif self.zero_since is not None and t - self.zero_since >= cfg["EMPTY_SECONDS"]:
            occupancy = "Empty"
        else:
            occupancy = "Uncertain"

        if occupancy == "Empty" and bright > cfg["LIGHT_LEVEL"]:
            self.lit_since = t if self.lit_since is None else self.lit_since
        else:
            self.lit_since = None
        lights_alert = self.lit_since is not None and t - self.lit_since >= cfg["LIGHT_SECONDS"]

        quality = "Blurry - flag for review" if blurry else "Clear"
        if blurry:
            self.blur_since = t if self.blur_since is None else self.blur_since
        else:
            self.blur_since = None
        warnings = [w for w, on in [
            ("TOO DARK", dark), ("HIGH MOTION", shaking),
            ("PEOPLE OVERLAP", any(p["overlapped"] for p in people)),
            ("COUNT MISMATCH", mismatch),
            ("FEED PERSISTENTLY BLURRY", self.blur_since is not None and t - self.blur_since > 5),
            ("LIGHTS ON, ROOM EMPTY (estimate)", lights_alert)] if on]

        states = Counter(p["state"] for p in people)
        stats = dict(time_s=round(t, 2),
                     motion="Motion detected" if changed > cfg["MOTION_RATIO"] else "No motion",
                     present=present, door_count=door_count, entries=self.entries,
                     exits=self.exits, unique_entries=self.unique,
                     seated=states["seated"], standing_moving=states["standing"],
                     unknown=states["unknown"], quality=quality, occupancy=occupancy,
                     warnings="; ".join(warnings), sharpness=round(sharp, 1),
                     brightness=round(bright, 1))
        return people, stats


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def annotate(frame, people, st, a, b, fps, banner):
    out = frame.copy()
    colors = {"seated": (255, 160, 0), "standing": (0, 220, 0), "unknown": (160, 160, 160)}
    labels = {"seated": "Seated", "standing": "Standing/Moving", "unknown": "Unknown"}
    cv2.line(out, a, b, (0, 255, 255), 2)
    for p in people:
        x1, y1, x2, y2 = map(int, p["box"])
        color = colors[p["state"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"ID {p['id']} {labels[p['state']]}", (x1, max(15, y1 - 6)),
                    0, 0.55, color, 2)
    lines = [f"{st['present']} currently present (door count {st['door_count']})",
             f"Entries {st['entries']} | Exits {st['exits']} | "
             f"{st['unique_entries']} unique entries (estimate)",
             f"Seated: {st['seated']}  Standing/Moving: {st['standing_moving']}  "
             f"Unknown: {st['unknown']}",
             f"{st['motion']} | {st['quality']} | {st['occupancy']}",
             f"FPS {fps:.1f}   [d] door  [c] blur calib  [r] reset  [q] quit"]
    scale = max(0.4, min(0.7, out.shape[1] / 1600))
    step = int(40 * scale)
    height = step * (len(lines) + bool(st["warnings"])) + 10
    out[:height] = (out[:height] * 0.35).astype(np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (10, step * (i + 1)), 0, scale, (255, 255, 255), 2)
    if st["warnings"]:
        cv2.putText(out, st["warnings"], (10, step * (len(lines) + 1)), 0, scale,
                    (0, 165, 255), 2)
    if banner and time.monotonic() - banner[2] < 2.0:      # show event for 2 s
        text, color, _ = banner
        h, w = out.shape[:2]
        (tw, th), _ = cv2.getTextSize(text, 0, 1.1, 3)
        x, y = (w - tw) // 2, h - 40
        cv2.rectangle(out, (x - 12, y - th - 12), (x + tw + 12, y + 14), (0, 0, 0), -1)
        cv2.putText(out, text, (x, y), 0, 1.1, color, 3)
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def load_model(name):
    from ultralytics import YOLO
    try:
        return YOLO(name)
    except Exception as e:                                  # noqa: BLE001
        print(f"Could not load {name} ({e}); trying {CFG['FALLBACK_MODEL']}")
        return YOLO(CFG["FALLBACK_MODEL"])


def save_logs(log_dir, rows, monitor, stream, wall, stopped):
    os.makedirs(log_dir, exist_ok=True)
    if rows:
        with open(os.path.join(log_dir, "frame_log.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0].keys())
            wr.writeheader()
            wr.writerows(rows)
    with open(os.path.join(log_dir, "events.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["time_s", "event", "track_id", "note"])
        wr.writeheader()
        wr.writerows(monitor.events)
    summary = dict(entries=monitor.entries, exits=monitor.exits,
                   unique_entries_estimate=monitor.unique,
                   present_at_end=rows[-1]["present"] if rows else 0,
                   processed_frames=len(rows),
                   analysed_fps=round(len(rows) / max(wall, 1e-6), 2),
                   wall_seconds=round(wall, 1), stopped_early=stopped,
                   door=[monitor.a, monitor.b], inside=monitor.inside, settings=CFG)
    with open(os.path.join(log_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if monitor.paths and stream is not None and stream.frame is not None:
        img = resize(stream.frame).copy()
        for tid, pts in monitor.paths.items():
            color = tuple(int(c) for c in np.random.default_rng(tid).integers(60, 256, 3))
            cv2.polylines(img, [np.array(pts, np.int32)], False, color, 2)
            cv2.circle(img, pts[0], 6, color, 2)
            cv2.circle(img, pts[-1], 6, color, -1)
        cv2.line(img, monitor.a, monitor.b, (0, 255, 255), 4)
        cv2.imwrite(os.path.join(log_dir, "paths.jpg"), img)
    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, indent=2))


def main():
    ap = argparse.ArgumentParser(description="Smart Campus live room monitor")
    ap.add_argument("--source", required=True,
                    help="video file, webcam index (0) or stream URL")
    ap.add_argument("--model", default=CFG["MODEL"])
    ap.add_argument("--imgsz", type=int, default=CFG["IMGSZ"])
    ap.add_argument("--fps", type=float, default=CFG["TARGET_FPS"],
                    help="frames analysed per second")
    ap.add_argument("--save", default=None, help="optional path for annotated MP4")
    ap.add_argument("--log-dir", default="results")
    args = ap.parse_args()
    CFG["MODEL"], CFG["IMGSZ"], CFG["TARGET_FPS"] = args.model, args.imgsz, args.fps

    src = int(args.source) if args.source.isdigit() else args.source
    stream = LatestFrame(src)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    # --- door setup -------------------------------------------------------
    if stream.is_file:                      # click on the first frame, then start
        setup_frame = resize(stream.first)
    else:                                   # live: start first, click on a live frame
        stream.start()
        t_wait = time.monotonic()
        while stream.read()[1] is None and time.monotonic() - t_wait < 10:
            time.sleep(0.05)
        if stream.read()[1] is None:
            raise RuntimeError("No frames received from the source")
        setup_frame = resize(stream.read()[1])
    door = pick_door(setup_frame)
    if door is None:
        stream.release()
        cv2.destroyAllWindows()
        return
    if stream.is_file:
        stream.start()
    a, b, inside = door
    print("Door:", a, b, "| Inside:", inside)

    # --- model --------------------------------------------------------------
    print("Loading model...")
    model = load_model(CFG["MODEL"])
    model.predict(setup_frame, imgsz=CFG["IMGSZ"], verbose=False)     # warm up
    model.predictor = None                  # fresh tracker for the real run

    monitor = RoomMonitor(CFG, a, b, inside, t0=stream.read()[2])
    writer, rows = None, []
    last_seq, last_infer, fps_smooth = -1, 0.0, 0.0
    start, stopped = time.monotonic(), False
    out_frame = None

    try:
        while True:
            seq, frame, t = stream.read()
            if stream.done and seq == last_seq:
                break
            now = time.monotonic()
            if frame is None or seq == last_seq or now - last_infer < 1 / CFG["TARGET_FPS"]:
                key = cv2.waitKey(1) & 0xFF
            else:
                frame = resize(frame)
                r = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                classes=[0], conf=0.1, imgsz=CFG["IMGSZ"], verbose=False)[0]
                ids, boxes, confs, kpts = [], [], [], []
                if r.boxes.id is not None and r.keypoints is not None:
                    ids = r.boxes.id.int().tolist()
                    boxes = r.boxes.xyxy.cpu().numpy()
                    confs = r.boxes.conf.tolist()
                    kpts = r.keypoints.data.cpu().numpy()
                people, st = monitor.update(frame, t, ids, boxes, confs, kpts)

                done_at = time.monotonic()
                inst = 1 / max(done_at - last_infer, 1e-6) if last_infer else 0.0
                fps_smooth = inst if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * inst
                last_seq, last_infer = seq, done_at

                st["fps"] = round(fps_smooth, 1)
                rows.append(st)
                out_frame = annotate(frame, people, st, a, b, fps_smooth, monitor.banner)
                if args.save:
                    if writer is None:
                        h, w = out_frame.shape[:2]
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 CFG["TARGET_FPS"], (w, h))
                    writer.write(out_frame)
                cv2.imshow(WIN, out_frame)
                key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                stopped = True
                break
            if key == ord("c"):
                monitor.recalibrate_blur(t)
                print("Blur baseline recalibrating...")
            elif key == ord("r"):
                monitor = RoomMonitor(CFG, a, b, inside, t0=t)
                model.predictor = None
                print("Counts reset.")
            elif key == ord("d"):
                if stream.is_file:
                    stream.paused = True
                new = pick_door(resize(stream.read()[1]))
                if new:
                    a, b, inside = new
                    monitor = RoomMonitor(CFG, a, b, inside, t0=stream.read()[2])
                    model.predictor = None
                    print("New door:", a, b, "| Inside:", inside, "(counts reset)")
                stream.paused = False
    except KeyboardInterrupt:
        stopped = True
    finally:
        wall = time.monotonic() - start
        stream.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        save_logs(args.log_dir, rows, monitor, stream, wall, stopped)


if __name__ == "__main__":
    main()