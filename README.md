# Smart Campus Room Monitor

A real-time computer vision pipeline that watches a single fixed camera (webcam, RTSP stream or video file) and reports, for one room:

- **Entries and exits** through a doorway you mark with three clicks
- **Current attendance** (people visible now) and a **door-based count**, with a mismatch flag
- **Unique entries** (an estimate that tries not to double-count people who leave and come back)
- **Seated vs. standing/moving** posture per person
- **Motion**, **blur**, **darkness** and **high-motion** quality flags
- **Room status**: Occupied / Empty / Uncertain, plus an optional "lights on, room empty" alert

It uses one YOLO pose model for people and keypoints, ByteTrack for identity, and plain OpenCV for everything else. No face recognition is used; the system does not identify anyone.

> **Status note.** All thresholds in this document are *starting values* that I tuned on my own clips. Results in the [Test results](#test-results) section must be filled in from your own runs; no accuracy figure is claimed.

---

## Table of contents

1. [Architecture](#architecture)
2. [Project layout](#project-layout)
3. [Setup](#setup)
4. [Running the pipeline](#running-the-pipeline)
5. [Demo steps for a new stream](#demo-steps-for-a-new-stream)
6. [On-screen layout and keys](#on-screen-layout-and-keys)
7. [How each output works](#how-each-output-works)
8. [Configuration and thresholds](#configuration-and-thresholds)
9. [Tracker settings](#tracker-settings)
10. [Output files](#output-files)
11. [Test results](#test-results)
12. [Troubleshooting](#troubleshooting)
13. [Written answers](#written-answers)
14. [Limitations](#limitations)
15. [Privacy, licensing and ethics](#privacy-licensing-and-ethics)
16. [Using the Colab notebook](#using-the-colab-notebook)

---

## Architecture

```
Capture thread (OpenCV)            keeps only the newest frame
        |
Process ~8 frames per second       slow inference skips frames instead of lagging
        |
        +--> YOLO26n-pose + ByteTrack      person boxes, 17 keypoints each,
        |            |                     track ID persisting across frames
        |            v
        |    Per-person logic              door crossing, posture, smoothing,
        |                                  clothing-colour signature
        |
        +--> Whole-frame checks (OpenCV)   blur, motion, brightness (no neural net)
                     |
                     v
        Room state, annotated window, event log
        (counts, occupancy, lights alert, quality warning, FPS)
```

| Tool | Role | Why |
|---|---|---|
| YOLO26n-pose (Ultralytics) | Detect people and keypoints | Many people in one pass; keypoints let us tell seated from standing |
| ByteTrack | Persistent track IDs | Light, built into Ultralytics, uses weak detections to hold tracks through partial occlusion |
| OpenCV | Capture, blur, motion, brightness, display, mouse clicks | Fast and easy to debug |
| MediaPipe | **Not used** | Would add a second model for a job the pose model already does |

If YOLO26 gives trouble on your machine, switch to `yolo11n-pose.pt`.

### Why a "latest frame" capture thread?

A background thread reads the source and keeps only the newest frame. If inference is slower than the stream, older frames are dropped rather than queued, so the display never falls behind real time. The same class handles a webcam index, an RTSP URL or a video file; video files are paced to play at their real speed so a file behaves like a live feed.

---

## Project layout

```
smart-campus/
├── pipeline.py        # main program (live window, door setup, all outputs)
├── README.md          # this file
├── requirements.txt   # pip freeze of the working environment
├── clips/             # test videos (not committed if large)
│   ├── test1.mp4
│   ├── test2.mp4
│   └── ...
├── results/           # written at the end of a run (see "Output files")
└── bytetrack.yaml     # copy of the tracker config, if edited
```

---

## Setup

Tested on: Python 3.11, VS Code with the Python extension. A GPU is **not** required; the nano model runs on CPU (check the FPS shown on screen).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

# 2. Install dependencies
pip install ultralytics opencv-python numpy lap

# 3. Save the exact versions used
pip freeze > requirements.txt
```

In VS Code run **Python: Select Interpreter** and choose the `.venv` environment.

**Download the model once, before any demo** (this command only checks the install; the real playback is controlled by `pipeline.py`):

```bash
yolo pose predict model=yolo26n-pose.pt source=clips/test1.mp4 show=True
```

To reproduce my environment exactly on another machine:

```bash
pip install -r requirements.txt
```

---

## Running the pipeline

```bash
# Video file (played at its real speed)
python pipeline.py --source clips/test1.mp4

# Webcam (index 0)
python pipeline.py --source 0

# RTSP stream
python pipeline.py --source rtsp://user:pass@192.168.1.10:554/stream
```

| Argument | Meaning |
|---|---|
| `--source` | Video file path, webcam index, or stream URL (required) |
| `--model` | Model weights (default `yolo26n-pose.pt`; falls back to `yolo11n-pose.pt` if loading fails) |
| `--imgsz` | Inference size (default 640; try 480 for more speed) |
| `--fps` | Frames analysed per second (default 8) |
| `--save` | Optional path for an annotated MP4, e.g. `--save out.mp4` |
| `--log-dir` | Folder for logs (default `results`) |

For a webcam with no real door, press `m` during door setup to use a default vertical line in the middle of the frame (inside = right side).

Press **q** in the video window to quit. If the stream ends or a network stream drops, the program stops (automatic reconnection is a possible extension).

### First-run checklist

1. Run the command above in a **fresh terminal** with the virtual environment active.
2. The first frame appears paused. Click the door (see next section).
3. Keep the camera view clear for the first 3 seconds (blur baseline and initial count).
4. Watch the on-screen FPS. The target is about **5-10 FPS** analysed.

---

## Demo steps for a new stream

1. Run `python pipeline.py --source clips/new_video.mp4`.
2. **Pause on the first frame and click three points:**
   1. one end of the door line
   2. the other end of the door line
   3. any point **inside the room**, clearly away from the line
3. Hold a clear view for 3 seconds so the program sets the blur baseline and the initial people count.
4. Check the FPS on screen.
5. Narrate one entry, one sit-down, one occlusion and one bad-frame warning.

**Order of operations differs by source type:**

- **Video file:** the door is clicked on the stored first frame, *then* playback starts, so no events are missed during setup.
- **Webcam / RTSP:** the stream starts first, and you click on a frame grabbed from the live feed.

**Choosing where to draw the line:** draw it where people are fully visible when they cross. The program tracks the *feet* (bottom-centre of the person box). If furniture or the frame edge hides feet at the door, draw the line at hip height and track the hip midpoint instead.

---

## On-screen layout and keys

The top panel shows:

- Entries, Exits, Unique entries (estimate)
- Motion detected / No motion
- Visible now, Door count
- Seated, Standing/Moving, Unknown
- Occupancy (Occupied / Empty / Uncertain)
- Quality (Clear / Blurry - flag for review)
- FPS
- Orange warning line when any flag is active

Each person box is labelled with its **ID** and **posture** and coloured by state: seated = orange-blue tone, standing/moving = green, unknown = grey. The door line is drawn in yellow.

| Key | Action |
|---|---|
| `d` | Redraw the door (three new clicks) |
| `c` | Recalibrate the blur baseline (use if the stream started blurry) |
| `r` | Reset counts |
| `q` | Quit |

---

## How each output works

Every output is a rule on top of the detections, smoothed over time so a single bad frame cannot change it.

### 1. Detection and tracking

```python
model.track(frame, persist=True, tracker="bytetrack.yaml",
            classes=[0], conf=0.1, imgsz=640, verbose=False)
```

- `classes=[0]` keeps only people.
- `persist=True` keeps track IDs between calls.
- The deliberately **low `conf=0.1`** lets ByteTrack receive weak detections, which it uses to keep a track alive through partial occlusion. Later logic applies its own stricter confidence (0.35) before counting a person as "visible".

### 2. Entries and exits (door line crossing)

- The door is a line segment (two clicks) plus one "inside" point. The inside point tells the program which side of the line is the room, so this works on any unseen camera view.
- Each person's foot point gets a **signed distance** to the line, flipped so inside is positive.
- A **dead band** (`margin`, about 1.5% of the frame width, minimum 8 px) around the line suppresses jitter: no zone change is recorded while the person is inside the band.
- A person is counted only when their zone changes from one side to the other **and** the crossing point lies along the door segment (with 15% slack at each end). The crossing location is computed from the path between the last position clearly on one side and the current position.
- A **1-second cooldown per track ID** blocks repeat events.
- Events are logged with time and track ID: `[ 12.50s] Entry detected (ID 3)`.

Behaviours this is designed for:

| Scenario | Expected result |
|---|---|
| Walk in, then out | 1 entry, then 1 exit |
| Stand on the line and sway | No repeated counts (dead band) |
| Step to the line and turn back | No count |
| Two people cross each other | IDs recover; any ID switch is noted |

### 3. ID handover

If a new ID appears within 2 seconds and about 8% of the frame width of where another ID just vanished, the new track **inherits** the old track's state (zone, posture history, colour signature, counted flag). This stops a tracker ID switch from losing a crossing.

### 4. Current attendance

Two numbers are shown because they answer different questions:

- **Visible now:** median count of tracked people (box confidence >= 0.35, on the room side of the door) over the last **2 seconds**.
- **Door count:** `initial people + entries - exits`, never below zero. *Initial people* is the median visible count (room side) during the first 3 seconds.

A **COUNT MISMATCH** warning appears when the two numbers differ for more than **10 seconds**. Neither number is silently overwritten: the gap indicates a missed crossing or a hidden person. If the camera only sees the doorway, the door count is the main number.

### 5. Unique entries (estimate)

Total unique people who entered is shown separately from total entry events, because a track ID can change when someone leaves and returns.

- On **EXIT**, the person's **clothing colour signature** (an HSV histogram of the middle 60% of the box) is stored in an `outside` list.
- On **ENTRY**, the signature is compared with everyone in `outside` using histogram correlation. If the best match is at or above **0.70**, it counts as a **returning person** (removed from `outside`, unique count not increased, except if they were inside at the start and have never been counted before). Otherwise unique entries increases by 1.
- Signatures are only updated from clear boxes: confidence >= 0.35, not overlapping another box (IoU <= 0.3) and good frame quality.

This is an **estimate**. Similar clothes or uniforms cause undercounting; lighting changes or a removed jacket cause overcounting.

### 6. Seated or standing

Using the COCO keypoints (shoulder, hip, knee, ankle) on either side:

1. Skip a side if shoulder, hip or knee confidence is below 0.5.
2. Normalise by torso length (shoulder-to-hip distance).
3. If the thigh is nearly flat (vertical knee-hip gap / torso < 0.5):
   - thigh running sideways (horizontal / torso > 0.6) -> **seated**
   - otherwise -> **unknown** (short thigh from a high camera or hidden knee)
4. If the ankle is visible and the knee angle is below 130 degrees -> **seated** (bent knee).
5. Otherwise -> **standing**.
6. If neither side has enough confidence -> **unknown**. Hidden legs are never called "seated".

Smoothing: each ID keeps its last **15** results and shows the **majority vote**, ignoring unknowns. A person who has clearly moved more than 6% of the frame width within the last second is shown as standing/moving. During bad-quality frames, the last smoothed posture is held.

Known weaknesses: bending, crouching and a front-facing camera can fool the rule; people behind desks are often "unknown" by design.

### 7. Frame quality and motion

Computed on a 640-px-wide grayscale copy:

| Measure | How |
|---|---|
| Sharpness | Variance of the Laplacian |
| Motion | Share of pixels whose blurred grayscale changed by more than 25 levels since the previous processed frame |
| Brightness | Mean grayscale value |

| Flag | Starting rule | How I calibrate |
|---|---|---|
| **Motion detected** / No motion | More than 1% of pixels changed | Walk past the camera |
| **BLURRY** ("Blurry - flag for review") | Sharpness below 40% of the median sharpness from the first 3 clear seconds | Defocus or shake the camera |
| **HIGH MOTION** | More than 15% of pixels changed | Walk past, then wave the camera |
| **TOO DARK** | Mean brightness below 50 | Switch off the lights |
| **PEOPLE OVERLAP** | Boxes overlap heavily (IoU > 0.3) | Have two people cross |
| **FEED PERSISTENTLY BLURRY** | Blurry for more than 5 seconds | Hold defocus |

Blur depends on the scene, so a baseline is used instead of one fixed number. If the stream *starts* blurry, the baseline is wrong: press `c` to recalibrate (or set `BLUR_THRESHOLD` to a fixed number). During bad frames the system holds posture and counts do not change from low-quality data.

### 8. Room status

| Status | Rule |
|---|---|
| **Occupied** | Visible median >= 1 |
| **Empty** | Zero visible, zero door count and good quality, continuously for 10 seconds |
| **Uncertain** | Anything else (dark frame, door count above zero with nobody visible, bad quality) |

A dark or defocused camera produces a warning and **never** reports "Empty".

### 9. Optional lights alert

`LIGHTS ON, ROOM EMPTY (estimate)` is raised after 30 seconds of Empty status with brightness above the calibrated level (110). Calibrate it with lights on and off. Daylight and camera auto-exposure can fool it, so it is an estimate.

---

## Configuration and thresholds

All starting values, in one place (`CFG`). Tune them on your own clips.

| Setting | Value | Meaning |
|---|---|---|
| `MODEL` | `yolo26n-pose.pt` | Nano pose model (fallback: `yolo11n-pose.pt`) |
| `IMGSZ` | 640 | Inference size |
| `TARGET_FPS` | 8 | Frames analysed per second of video |
| `REALTIME` | True | Behave like a live stream; drop frames when behind |
| `MAX_WIDTH` | 1280 | Frames wider than this are downscaled |
| `PERSON_CONF` | 0.35 | Minimum box confidence to count a person as visible |
| `MOTION_RATIO` | 0.01 | Share of changed pixels = "Motion detected" |
| `HIGH_MOTION` | 0.15 | Share of changed pixels = HIGH MOTION warning |
| `BLUR_RATIO` | 0.40 | Blurry if below this share of baseline sharpness |
| `BLUR_THRESHOLD` | None | Fixed sharpness number, if the video starts blurry |
| `DARK_LEVEL` | 50 | Mean brightness below this = TOO DARK |
| `REID_THRESHOLD` | 0.70 | Clothing-colour match for a returning person |
| `EMPTY_SECONDS` | 10 | Seconds of empty before status = Empty |
| `LIGHT_LEVEL` | 110 | Brightness above this = lights on |
| `LIGHT_SECONDS` | 30 | Seconds of empty + lit before the lights alert |
| `BASELINE_SECONDS` | 3 | Initial window for blur baseline and initial count |

Other fixed values in the logic: crossing dead band 1.5% of frame width (min 8 px); per-ID event cooldown 1 s; posture vote window 15; mismatch delay 10 s; visible-count window 2 s; ID handover 2 s and 8% of frame width.

---

## Tracker settings

Included here because very low frame rates hurt tracking (people move farther between processed frames).

- Tracker: **ByteTrack** (`bytetrack.yaml`, Ultralytics default unless edited)
- Detection confidence passed to the tracker: `conf=0.1`
- `persist=True`, classes `[0]` (person only)
- Inference size: `imgsz=640`
- Processed frame rate: about 8 FPS

If you changed the tracker file, list the changes here:

```
track_buffer: <default / value>
(other changes: ...)
```

---

## Output files

Written to `results/` at the end of a run:

| File | Content |
|---|---|
| `events.csv` | Time, event (ENTRY/EXIT), track ID, note (e.g. "returning person") |
| `frame_log.csv` | Per processed frame: time, motion, present, door count, entries, exits, unique entries, seated, standing/moving, unknown, quality, occupancy, warnings, sharpness, brightness |
| `summary.json` | Totals, analysed FPS, wall time, door points, and all settings used |
| `paths.jpg` | Foot paths of every track drawn over the first frame (hollow = start, filled = end) |
| *your `--save` path* | Annotated video (only if `--save` is used) |

No raw video is stored beyond the annotated output.

---

## Test results

Report true and predicted numbers honestly. Fill in from your own manual tally of each clip; do not claim an accuracy figure.

| Clip | Length | True entries | Pred. entries | True exits | Pred. exits | Posture notes | Analysed FPS | Errors / notes |
|---|---|---|---|---|---|---|---|---|
| test1.mp4 | | | | | | | | |
| test2.mp4 | | | | | | | | |
| unseen clip | | | | | | | | |

Scenario checks:

| Scenario | Expected | Observed |
|---|---|---|
| Walk in, then out | 1 entry, 1 exit | |
| Stand on line and sway | No repeated counts | |
| Step to line and turn back | No count | |
| Two people cross | IDs recover; switches noted | |
| Sit, stand, hide legs behind desk | Seated, standing, unknown | |
| Empty room | EMPTY after 10 s | |
| Dark or defocused camera | Warning; not falsely EMPTY | |

### Choosing test videos

- Fixed camera: no cuts, zooms or panning.
- One clear doorway and full bodies, ideally including knees.
- Actions: entries, exits, a return, sitting, standing, walking, two people crossing, and an empty period.
- About 1-5 minutes at 720p is practical.
- Do not join separate clips to fake one sequence; the cuts break tracking.
- Check each dataset's or clip's licence before use. WiseNET is a candidate (fixed indoor cameras, door entry/exit, sitting/standing, entry/exit annotations), but it is a single 10.7 GB download; use one camera's video at a time and preview it first.

---

## Troubleshooting

| Problem | First fix |
|---|---|
| FPS too low | Use `imgsz=480`; process fewer frames; try ONNX or OpenVINO export |
| Missed crossings | Raise FPS; move the line to where people are fully visible |
| IDs change often | Raise `track_buffer` in a copied `bytetrack.yaml`; improve the camera angle |
| Double counts | Increase the margin and the cooldown |
| Posture flickers | Lengthen the vote window; require higher keypoint confidence |
| Distant people missed | Use `imgsz=960` or a larger model, if FPS allows |
| Model download fails during demo | Run the `yolo pose predict ...` check once beforehand while online |
| `Cannot open <source>` | Check the path, or convert the video to H.264 MP4 |
| Window does not accept clicks | Run locally (not in Colab); click inside the OpenCV window |

---

## Written answers

*(Draft answers; rewrite in your own words using what you actually observed.)*

**1. How would you scale from one camera to 500, and where would it break first?**
I would run inference on edge boxes near the cameras and send only events and counts to a central server. If all streams went to one place, I expect GPU inference or video decoding and network bandwidth to break first; a benchmark would show which. I would also need per-camera settings (door line, thresholds), reconnection and health monitoring.

**2. How would you avoid double-counting or losing a person who briefly leaves view?**
ByteTrack holds a track through short gaps, and counts change only on a confirmed line crossing with a dead band and cooldown. A new ID that appears near where one just vanished inherits its state. For longer gaps, my prototype matches clothing colour to people who exited. This fails with uniforms, so production would need a stronger appearance re-identification model.

**3. How would you handle a consistently blurry feed?**
I would flag it after several seconds, mark counts and occupancy as unreliable, and alert someone to check the camera. I would not silently skip it or report the room empty. Brief blurry frames only hold the last stable state.

---

## Limitations

- A single door line assumes **one visible doorway**.
- People already inside but hidden at startup are missed from the door count.
- Unique entries are an **estimate** based on clothing colour; similar clothes cause undercounting, lighting or clothing changes cause overcounting.
- The system does not recognise students; face recognition is part of the wider goal, not this task.
- Posters, screens or reflections may be detected as people.
- Posture is unreliable when legs are hidden, when people bend or crouch, and with front-facing or very high cameras.
- Low frame rates reduce tracking quality.
- The lights alert is affected by daylight and camera auto-exposure.
- Results were tested on a small number of clips; behaviour on very different scenes is not guaranteed.

---

## Privacy, licensing and ethics

- The system does **not** identify anyone and does not need to save raw video. Clothing-colour signatures are used only in memory for the session.
- A real deployment would still need **consent, notice and a data retention policy**.
- **Ultralytics** is offered under **AGPL-3.0 or an Enterprise licence**. A commercial product would need this licensing reviewed.
- If MediaPipe is ever added, use the Tasks API; the older `mp.solutions` code was removed in recent releases.

---

## Using the Colab notebook

`smart_campus_colab.ipynb` contains the same detection logic (`crossing`, `posture`, `signature`, `frame_checks`, `RoomMonitor`, `annotate`) for trying ideas on a saved clip with a hosted GPU. It differs from the local pipeline in these ways:

- The video is **uploaded** (or read from Drive) instead of streamed from a webcam/RTSP source.
- The door is marked through a browser click widget (or typed `MANUAL_POINTS`) instead of an OpenCV mouse callback.
- Frames are shown in the notebook and an annotated MP4 plus logs are downloaded at the end.

Use Colab only for experiments. The task's live demo runs locally with `pipeline.py`, because Colab does not provide a normal live OpenCV window.