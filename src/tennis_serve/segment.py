from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path


LABELS = ("serve_candidate", "stroke_candidate", "volley_candidate", "unknown")
LABEL_KEYS = {
    "serve_candidate": "serve",
    "stroke_candidate": "stroke",
    "volley_candidate": "volley",
    "unknown": "unknown",
}


@dataclass(frozen=True)
class FrameMetrics:
    frame_index: int
    timestamp: float
    center_x: float
    center_y: float
    wrist_high: float
    overhead: float
    knee_bend: float
    arm_extension: float
    motion: float


def read_pose_metrics(pose_csv: Path) -> list[FrameMetrics]:
    if not pose_csv.exists():
        raise FileNotFoundError(f"pose.csv not found: {pose_csv}")

    frames: dict[int, dict[str, object]] = {}
    with pose_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            frame_index = int(row["frame_index"])
            entry = frames.setdefault(
                frame_index,
                {
                    "timestamp": float(row["timestamp_ms"]) / 1000.0,
                    "landmarks": {},
                    "angles": {
                        "left_elbow_angle": _float_or_nan(row["left_elbow_angle"]),
                        "right_elbow_angle": _float_or_nan(row["right_elbow_angle"]),
                        "left_knee_angle": _float_or_nan(row["left_knee_angle"]),
                        "right_knee_angle": _float_or_nan(row["right_knee_angle"]),
                    },
                },
            )
            landmarks = entry["landmarks"]
            assert isinstance(landmarks, dict)
            landmarks[row["landmark_name"]] = {
                "x": float(row["x"]),
                "y": float(row["y"]),
                "visibility": float(row["visibility"]),
            }

    raw_metrics = [_frame_metrics(frame_index, data) for frame_index, data in sorted(frames.items())]
    return _attach_motion([metric for metric in raw_metrics if metric is not None])


def write_timeline(metrics: list[FrameMetrics], timeline_csv: Path) -> None:
    timeline_csv.parent.mkdir(parents=True, exist_ok=True)
    with timeline_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "frame_index",
                "timestamp",
                "center_x",
                "center_y",
                "wrist_high",
                "overhead",
                "knee_bend",
                "arm_extension",
                "motion",
            ],
        )
        writer.writeheader()
        for metric in metrics:
            writer.writerow(
                {
                    "frame_index": metric.frame_index,
                    "timestamp": f"{metric.timestamp:.3f}",
                    "center_x": f"{metric.center_x:.6f}",
                    "center_y": f"{metric.center_y:.6f}",
                    "wrist_high": f"{metric.wrist_high:.6f}",
                    "overhead": f"{metric.overhead:.6f}",
                    "knee_bend": f"{metric.knee_bend:.6f}",
                    "arm_extension": f"{metric.arm_extension:.6f}",
                    "motion": f"{metric.motion:.6f}",
                }
            )


def build_segments(metrics: list[FrameMetrics], window_seconds: float = 6.0) -> list[dict[str, object]]:
    if not metrics:
        return []

    candidates = _motion_peaks(metrics)
    segments = []
    half_window = window_seconds / 2
    for index, peak in enumerate(candidates, start=1):
        start = max(metrics[0].timestamp, peak.timestamp - half_window)
        end = min(metrics[-1].timestamp, peak.timestamp + half_window)
        window = [metric for metric in metrics if start <= metric.timestamp <= end]
        label, confidence, note = classify_window(window)
        segments.append(
            {
                "id": f"auto-{index:03d}",
                "start": round(start, 3),
                "end": round(end, 3),
                "label": label,
                "confidence": round(confidence, 3),
                "note": note,
                "source": "auto",
                "representative": False,
            }
        )

    return _merge_close_segments(segments)


def classify_window(window: list[FrameMetrics]) -> tuple[str, float, str]:
    if not window:
        return "unknown", 0.0, "no pose data"

    overhead_ratio = sum(metric.overhead for metric in window) / len(window)
    motion_peak = max(metric.motion for metric in window)
    knee_peak = max(metric.knee_bend for metric in window)
    center_y = sum(metric.center_y for metric in window) / len(window)
    extension_peak = max(metric.arm_extension for metric in window)

    if overhead_ratio >= 0.25 and motion_peak >= 0.45:
        confidence = min(0.95, 0.5 + overhead_ratio * 0.5 + motion_peak * 0.1)
        return "serve_candidate", confidence, "wrist above head with large motion"

    if center_y <= 0.56 and extension_peak < 0.36 and motion_peak < 0.75:
        confidence = min(0.85, 0.45 + (0.56 - center_y) + (0.36 - extension_peak))
        return "volley_candidate", confidence, "compact motion and forward court position"

    if motion_peak >= 0.25 or extension_peak >= 0.35:
        confidence = min(0.85, 0.45 + motion_peak * 0.18 + knee_peak * 0.2)
        return "stroke_candidate", confidence, "lateral arm motion without sustained overhead pose"

    return "unknown", 0.35, "low motion or ambiguous pose"


def write_segments(segments: list[dict[str, object]], segments_csv: Path) -> None:
    segments_csv.parent.mkdir(parents=True, exist_ok=True)
    indexed_segments = assign_segment_indexes(segments)
    with segments_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "index", "start", "end", "label", "confidence", "note", "source", "representative"],
        )
        writer.writeheader()
        for segment in indexed_segments:
            writer.writerow(
                {
                    "id": segment["id"],
                    "index": int(segment.get("index", 0)),
                    "start": f'{float(segment["start"]):.3f}',
                    "end": f'{float(segment["end"]):.3f}',
                    "label": segment["label"],
                    "confidence": f'{float(segment.get("confidence", 0.0)):.3f}',
                    "note": segment.get("note", ""),
                    "source": segment.get("source", "manual"),
                    "representative": "1" if bool(segment.get("representative", False)) else "0",
                }
            )


def read_segments(segments_csv: Path) -> list[dict[str, object]]:
    if not segments_csv.exists():
        return []
    with segments_csv.open(newline="", encoding="utf-8") as handle:
        segments = [
            {
                "id": row["id"],
                "index": int(row.get("index") or 0),
                "start": float(row["start"]),
                "end": float(row["end"]),
                "label": row["label"],
                "confidence": float(row["confidence"] or 0),
                "note": row["note"],
                "source": row["source"],
                "representative": _truthy(row.get("representative", "")),
            }
            for row in csv.DictReader(handle)
        ]
    return assign_segment_indexes(segments)


def write_segments_json(segments: list[dict[str, object]], labels_json: Path) -> None:
    indexed_segments = assign_segment_indexes(segments)
    labels_json.write_text(json.dumps({"segments": indexed_segments}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def assign_segment_indexes(segments: list[dict[str, object]]) -> list[dict[str, object]]:
    counters = {label_key: 0 for label_key in LABEL_KEYS.values()}
    indexed_segments = sorted(segments, key=lambda segment: (float(segment["start"]), float(segment["end"])))
    for segment in indexed_segments:
        key = label_key(str(segment.get("label", "unknown")))
        counters[key] = counters.get(key, 0) + 1
        segment["index"] = counters[key]
        segment["selector"] = f"{key}:{counters[key]}"
    return indexed_segments


def label_key(label: str) -> str:
    return LABEL_KEYS.get(label, "unknown")


def ensure_auto_segments(output_dir: Path, force: bool = False) -> list[dict[str, object]]:
    pose_csv = output_dir / "pose.csv"
    timeline_csv = output_dir / "timeline.csv"
    segments_csv = output_dir / "segments.csv"
    labels_json = output_dir / "labels.json"

    if segments_csv.exists() and not force:
        return read_segments(segments_csv)

    metrics = read_pose_metrics(pose_csv)
    write_timeline(metrics, timeline_csv)
    segments = build_segments(metrics)
    write_segments(segments, segments_csv)
    write_segments_json(segments, labels_json)
    return segments


def _float_or_nan(value: str) -> float:
    if not value:
        return math.nan
    return float(value)


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _visible(landmark: dict[str, float]) -> bool:
    return landmark["visibility"] >= 0.35


def _mean_landmark(landmarks: dict[str, dict[str, float]], names: tuple[str, ...]) -> tuple[float, float] | None:
    points = [landmarks[name] for name in names if name in landmarks and _visible(landmarks[name])]
    if not points:
        return None
    return sum(point["x"] for point in points) / len(points), sum(point["y"] for point in points) / len(points)


def _frame_metrics(frame_index: int, data: dict[str, object]) -> FrameMetrics | None:
    landmarks = data["landmarks"]
    angles = data["angles"]
    assert isinstance(landmarks, dict)
    assert isinstance(angles, dict)

    center = _mean_landmark(landmarks, ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    shoulders = _mean_landmark(landmarks, ("left_shoulder", "right_shoulder"))
    if center is None or shoulders is None:
        return None

    wrists = [landmarks[name] for name in ("left_wrist", "right_wrist") if name in landmarks and _visible(landmarks[name])]
    elbows = [landmarks[name] for name in ("left_elbow", "right_elbow") if name in landmarks and _visible(landmarks[name])]
    if not wrists:
        return None

    wrist_high = min(wrist["y"] for wrist in wrists)
    nose_y = landmarks.get("nose", {"y": shoulders[1]})["y"]
    overhead = 1.0 if wrist_high < min(nose_y + 0.03, shoulders[1] - 0.08) else 0.0

    knee_values = [angles[key] for key in ("left_knee_angle", "right_knee_angle") if not math.isnan(angles[key])]
    knee_bend = max(0.0, (170.0 - min(knee_values, default=170.0)) / 80.0)

    arm_extension = 0.0
    for wrist in wrists:
        for elbow in elbows:
            arm_extension = max(arm_extension, _distance(wrist, elbow))

    return FrameMetrics(
        frame_index=frame_index,
        timestamp=float(data["timestamp"]),
        center_x=center[0],
        center_y=center[1],
        wrist_high=wrist_high,
        overhead=overhead,
        knee_bend=knee_bend,
        arm_extension=arm_extension,
        motion=0.0,
    )


def _attach_motion(metrics: list[FrameMetrics]) -> list[FrameMetrics]:
    if not metrics:
        return []
    with_motion = [metrics[0]]
    for previous, current in zip(metrics, metrics[1:]):
        dt = max(0.001, current.timestamp - previous.timestamp)
        center_motion = abs(current.center_x - previous.center_x) + abs(current.center_y - previous.center_y)
        wrist_motion = abs(current.wrist_high - previous.wrist_high)
        motion = (center_motion + wrist_motion * 1.6) / dt
        with_motion.append(
            FrameMetrics(
                frame_index=current.frame_index,
                timestamp=current.timestamp,
                center_x=current.center_x,
                center_y=current.center_y,
                wrist_high=current.wrist_high,
                overhead=current.overhead,
                knee_bend=current.knee_bend,
                arm_extension=current.arm_extension,
                motion=motion,
            )
        )
    return with_motion


def _motion_peaks(metrics: list[FrameMetrics]) -> list[FrameMetrics]:
    ranked = sorted(metrics, key=lambda metric: metric.motion + metric.overhead * 0.35, reverse=True)
    selected: list[FrameMetrics] = []
    min_gap = 5.0
    for metric in ranked:
        if metric.motion < 0.18 and metric.overhead < 0.5:
            continue
        if any(abs(metric.timestamp - other.timestamp) < min_gap for other in selected):
            continue
        selected.append(metric)
        if len(selected) >= 36:
            break
    return sorted(selected, key=lambda metric: metric.timestamp)


def _merge_close_segments(segments: list[dict[str, object]]) -> list[dict[str, object]]:
    if not segments:
        return []
    merged = [segments[0]]
    for segment in segments[1:]:
        previous = merged[-1]
        if segment["label"] == previous["label"] and float(segment["start"]) - float(previous["end"]) <= 1.0:
            previous["end"] = segment["end"]
            previous["confidence"] = max(float(previous["confidence"]), float(segment["confidence"]))
            previous["note"] = f'{previous["note"]}; {segment["note"]}'
            continue
        merged.append(segment)
    for index, segment in enumerate(merged, start=1):
        segment["id"] = f"auto-{index:03d}" if segment.get("source") == "auto" else str(segment["id"])
    return merged


def _distance(a: dict[str, float], b: dict[str, float]) -> float:
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])
