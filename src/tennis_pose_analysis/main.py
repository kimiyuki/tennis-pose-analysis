from __future__ import annotations

import argparse
import csv
import math
import shutil
import statistics
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from tennis_pose_analysis.segment import assign_segment_indexes, ensure_auto_segments, label_key, read_segments
from tennis_pose_analysis.web import run_server


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

POSE_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),
    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (24, 26),
    (25, 27),
    (26, 28),
    (27, 29),
    (28, 30),
    (29, 31),
    (30, 32),
    (27, 31),
    (28, 32),
]


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        if self.fps <= 0:
            return 0.0
        return self.frame_count / self.fps


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be greater than or equal to 0")
    return parsed


def confidence_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0 or parsed > 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def open_video(path: Path) -> tuple[cv2.VideoCapture, VideoInfo]:
    if not path.exists():
        raise FileNotFoundError(f"Input video does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Input path is not a file: {path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError(f"Could not read video metadata: {path}")

    return capture, VideoInfo(fps=fps, width=width, height=height, frame_count=frame_count)


def ensure_model(model_path: Path, download_model: bool) -> Path:
    model_path = model_path.resolve()
    if model_path.exists():
        return model_path
    if not download_model:
        raise FileNotFoundError(
            f"Pose model does not exist: {model_path}. "
            "Run without --no-download-model or pass --model-path."
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe pose model to {model_path}")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


def angle_degrees(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator == 0:
        return math.nan
    cosine = np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def landmark_points(landmarks: list[object], width: int, height: int) -> dict[str, np.ndarray]:
    points = {}
    for name, landmark in zip(LANDMARK_NAMES, landmarks):
        points[name] = np.array([landmark.x * width, landmark.y * height], dtype=float)
    return points


def sample_angles(landmarks: list[object], width: int, height: int) -> dict[str, float]:
    points = landmark_points(landmarks, width, height)
    return {
        "left_elbow_angle": angle_degrees(points["left_shoulder"], points["left_elbow"], points["left_wrist"]),
        "right_elbow_angle": angle_degrees(points["right_shoulder"], points["right_elbow"], points["right_wrist"]),
        "left_knee_angle": angle_degrees(points["left_hip"], points["left_knee"], points["left_ankle"]),
        "right_knee_angle": angle_degrees(points["right_hip"], points["right_knee"], points["right_ankle"]),
    }


def write_landmarks(
    writer: csv.DictWriter,
    frame_index: int,
    timestamp_ms: float,
    landmarks: list[object],
    width: int,
    height: int,
) -> dict[str, float]:
    angles = sample_angles(landmarks, width, height)
    for index, landmark in enumerate(landmarks):
        writer.writerow(
            {
                "frame_index": frame_index,
                "timestamp_ms": f"{timestamp_ms:.3f}",
                "landmark_index": index,
                "landmark_name": LANDMARK_NAMES[index],
                "x": f"{landmark.x:.8f}",
                "y": f"{landmark.y:.8f}",
                "z": f"{landmark.z:.8f}",
                "visibility": f"{landmark.visibility:.8f}",
                "x_px": f"{landmark.x * width:.3f}",
                "y_px": f"{landmark.y * height:.3f}",
                **{key: f"{value:.3f}" if not math.isnan(value) else "" for key, value in angles.items()},
            }
        )
    return angles


def draw_pose(frame: np.ndarray, landmarks: list[object], width: int, height: int) -> None:
    points = []
    for landmark in landmarks:
        points.append((round(landmark.x * width), round(landmark.y * height), landmark.visibility))

    for start, end in POSE_CONNECTIONS:
        start_x, start_y, start_visibility = points[start]
        end_x, end_y, end_visibility = points[end]
        if start_visibility >= 0.35 and end_visibility >= 0.35:
            cv2.line(frame, (start_x, start_y), (end_x, end_y), (90, 220, 120), 3, cv2.LINE_AA)

    for x, y, visibility in points:
        if visibility >= 0.35:
            cv2.circle(frame, (x, y), 4, (30, 90, 255), -1, cv2.LINE_AA)


def target_frame_indexes(
    info: VideoInfo,
    frame_step: int,
    max_frames: int,
    start_frame: int,
    limit_frame: int,
) -> set[int]:
    if max_frames <= 0:
        return set()

    last_frame = max(start_frame, min(info.frame_count, limit_frame) - 1)
    if last_frame == start_frame:
        return {start_frame}

    indexes = np.linspace(start_frame, last_frame, num=max_frames, dtype=int)
    sampled_indexes = {int(index // frame_step * frame_step) for index in indexes}
    return {index for index in sampled_indexes if start_frame <= index <= last_frame}


def write_summary(
    path: Path,
    input_video: Path,
    output_dir: Path,
    info: VideoInfo,
    processed_frames: int,
    detected_frames: int,
    sample_fps: float,
    start_seconds: float,
    max_seconds: float | None,
    saved_frames: int,
    angle_samples: list[dict[str, float]],
) -> None:
    detection_rate = detected_frames / processed_frames if processed_frames else 0.0
    duration_note = f"{max_seconds:.1f}秒" if max_seconds is not None else "全編"
    angle_lines = angle_summary_lines(angle_samples)
    path.write_text(
        "\n".join(
            [
                "# Tennis Pose Analysis Summary",
                "",
                f"- input_video: `{input_video}`",
                f"- output_dir: `{output_dir}`",
                f"- source_resolution: {info.width}x{info.height}",
                f"- source_fps: {info.fps:.3f}",
                f"- source_duration_seconds: {info.duration_seconds:.3f}",
                f"- analyzed_start_seconds: {start_seconds:.3f}",
                f"- analyzed_range: {duration_note}",
                f"- sample_fps: {sample_fps:.3f}",
                f"- processed_frames: {processed_frames}",
                f"- detected_frames: {detected_frames}",
                f"- detection_rate: {detection_rate:.3f}",
                f"- representative_frames: {saved_frames}",
                "",
                "## 簡易指標",
                "",
                *angle_lines,
                "",
                "## 見方",
                "",
                "- `annotated.mp4`: 骨格を重ねた確認用動画です。",
                "- `pose.csv`: 各フレームの関節座標と、肘・膝角度の簡易計算です。",
                "- `frames/`: 代表フレームです。撮影条件やフォームの比較に使います。",
                "",
                "## 後方撮影の注意",
                "",
                "後ろからの単眼動画では、体の開き、肩腰の回旋、打点の前後方向は推定が弱くなります。",
                "この出力は、まず検出の安定性、左右バランス、膝の沈み込み、フォロースルーの再現性を見る用途に寄せます。",
                "",
            ]
        ),
        encoding="utf-8",
    )


def angle_summary_lines(angle_samples: list[dict[str, float]]) -> list[str]:
    if not angle_samples:
        return ["- pose_angles: 検出なし"]

    labels = {
        "left_elbow_angle": "left_elbow_angle",
        "right_elbow_angle": "right_elbow_angle",
        "left_knee_angle": "left_knee_angle",
        "right_knee_angle": "right_knee_angle",
    }
    lines = []
    for key, label in labels.items():
        values = [sample[key] for sample in angle_samples if not math.isnan(sample[key])]
        if not values:
            lines.append(f"- {label}: no data")
            continue
        lines.append(
            f"- {label}: min={min(values):.1f}, median={statistics.median(values):.1f}, max={max(values):.1f}"
        )
    return lines


def transcode_for_browser(video_path: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False

    temp_path = video_path.with_name(f"{video_path.stem}.h264{video_path.suffix}")
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp_path),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    temp_path.replace(video_path)
    return True


def analyze_video(args: argparse.Namespace) -> int:
    input_video = args.video.resolve()
    model_path = ensure_model(args.model_path, args.download_model)
    output_dir = args.output_dir or Path("outputs") / input_video.stem
    output_dir = output_dir.resolve()
    frames_dir = output_dir / "frames"
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frames_dir.glob("frame_*.jpg"):
        old_frame.unlink()

    capture, info = open_video(input_video)
    sample_fps = min(args.sample_fps, info.fps)
    frame_step = max(1, round(info.fps / sample_fps))
    start_frame = min(info.frame_count - 1, max(0, int(info.fps * args.start_seconds)))
    limit_frame = info.frame_count
    if args.max_seconds is not None:
        limit_frame = min(limit_frame, start_frame + max(1, int(info.fps * args.max_seconds)))

    frame_targets = target_frame_indexes(info, frame_step, args.representative_frames, start_frame, limit_frame)
    annotated_path = output_dir / "annotated.mp4"
    pose_path = output_dir / "pose.csv"
    summary_path = output_dir / "summary.md"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(annotated_path), fourcc, sample_fps, (info.width, info.height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create annotated video: {annotated_path}")

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    processed_frames = 0
    detected_frames = 0
    saved_frames = 0
    angle_samples: list[dict[str, float]] = []

    fieldnames = [
        "frame_index",
        "timestamp_ms",
        "landmark_index",
        "landmark_name",
        "x",
        "y",
        "z",
        "visibility",
        "x_px",
        "y_px",
        "left_elbow_angle",
        "right_elbow_angle",
        "left_knee_angle",
        "right_knee_angle",
    ]

    try:
        with pose_path.open("w", newline="", encoding="utf-8") as pose_file:
            csv_writer = csv.DictWriter(pose_file, fieldnames=fieldnames)
            csv_writer.writeheader()
            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=VisionRunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=args.min_detection_confidence,
                min_pose_presence_confidence=args.min_presence_confidence,
                min_tracking_confidence=args.min_tracking_confidence,
                output_segmentation_masks=False,
            )
            with PoseLandmarker.create_from_options(options) as landmarker:
                capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                frame_index = start_frame
                while frame_index < limit_frame:
                    ok, frame = capture.read()
                    if not ok:
                        break

                    should_sample = frame_index % frame_step == 0
                    if should_sample:
                        timestamp_ms = 1000.0 * frame_index / info.fps
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        result = landmarker.detect_for_video(mp_image, round(timestamp_ms))

                        annotated = frame.copy()
                        if result.pose_landmarks:
                            detected_frames += 1
                            landmarks = result.pose_landmarks[0]
                            angles = write_landmarks(
                                csv_writer,
                                frame_index,
                                timestamp_ms,
                                landmarks,
                                info.width,
                                info.height,
                            )
                            angle_samples.append(angles)
                            draw_pose(annotated, landmarks, info.width, info.height)

                        if frame_index in frame_targets:
                            frame_name = f"frame_{frame_index:06d}_{timestamp_ms:010.0f}ms.jpg"
                            cv2.imwrite(str(frames_dir / frame_name), annotated)
                            saved_frames += 1

                        writer.write(annotated)
                        processed_frames += 1

                    frame_index += 1
    finally:
        writer.release()
        capture.release()

    write_summary(
        summary_path,
        input_video,
        output_dir,
        info,
        processed_frames,
        detected_frames,
        sample_fps,
        args.start_seconds,
        args.max_seconds,
        saved_frames,
        angle_samples,
    )

    if args.browser_compatible_video:
        transcoded = transcode_for_browser(annotated_path)
        if transcoded:
            print(f"Re-encoded {annotated_path} for browser playback")
        else:
            print("Skipped browser-compatible video re-encode because ffmpeg was not found")

    print(f"Wrote {annotated_path}")
    print(f"Wrote {pose_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {frames_dir}")
    return 0


def segment_video(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    segments = ensure_auto_segments(output_dir, force=args.force)
    print(f"Wrote {output_dir / 'timeline.csv'}")
    print(f"Wrote {output_dir / 'segments.csv'}")
    print(f"Wrote {output_dir / 'labels.json'}")
    print(f"Detected {len(segments)} candidate segments")
    return 0


def analyze_representatives(args: argparse.Namespace) -> int:
    overview_dir = args.output_dir.resolve()
    source_video = args.video.resolve()
    all_segments = assign_segment_indexes(read_segments(overview_dir / "segments.csv"))
    if args.select:
        selected = set(parse_segment_selectors(args.select))
        segments = [segment for segment in all_segments if segment_selector(segment) in selected]
        missing = selected - {segment_selector(segment) for segment in segments}
        if missing:
            raise RuntimeError(f"Selected segments not found: {', '.join(sorted(missing))}")
    else:
        segments = [segment for segment in all_segments if segment.get("representative")]

    if not segments:
        raise RuntimeError(
            f"No target segments found in {overview_dir / 'segments.csv'}. "
            "Mark segments as representative in the web UI or pass --select serve:1."
        )

    for segment in segments:
        label = label_key(str(segment["label"]))
        selector = segment_selector(segment)
        segment_id = str(segment["id"])
        start = max(0.0, float(segment["start"]) - args.padding_seconds)
        end = float(segment["end"]) + args.padding_seconds
        output_dir = overview_dir / "deep" / label / segment_slug(segment)
        analyze_args = argparse.Namespace(
            video=source_video,
            output_dir=output_dir,
            sample_fps=args.sample_fps,
            max_seconds=end - start,
            start_seconds=start,
            representative_frames=args.representative_frames,
            model_path=args.model_path,
            download_model=args.download_model,
            min_detection_confidence=args.min_detection_confidence,
            min_presence_confidence=args.min_presence_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
            browser_compatible_video=args.browser_compatible_video,
        )
        print(f"Analyzing {selector} ({segment_id}) {start:.3f}-{end:.3f}s")
        analyze_video(analyze_args)

    print(f"Analyzed {len(segments)} representative segments")
    return 0


def parse_segment_selectors(values: list[str]) -> list[str]:
    selectors = []
    aliases = {"s": "serve", "serve": "serve", "st": "stroke", "stroke": "stroke", "v": "volley", "volley": "volley"}
    for value in values:
        for raw_selector in value.split(","):
            raw_selector = raw_selector.strip().lower()
            if not raw_selector:
                continue
            if ":" not in raw_selector:
                raise argparse.ArgumentTypeError(f"Invalid selector: {raw_selector}. Use serve:1, stroke:2, volley:1.")
            raw_label, raw_index = raw_selector.split(":", 1)
            label = aliases.get(raw_label)
            if label is None:
                raise argparse.ArgumentTypeError(f"Invalid selector label: {raw_label}")
            try:
                index = int(raw_index)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(f"Invalid selector index: {raw_index}") from exc
            if index <= 0:
                raise argparse.ArgumentTypeError("Selector index must be greater than 0")
            selectors.append(f"{label}:{index}")
    return selectors


def segment_selector(segment: dict[str, object]) -> str:
    return f"{label_key(str(segment['label']))}:{int(segment['index'])}"


def segment_slug(segment: dict[str, object]) -> str:
    return f"{label_key(str(segment['label']))}-{int(segment['index']):03d}"


def open_web(args: argparse.Namespace) -> int:
    run_server(args.output_dir, args.host, args.port, args.open_browser)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tennis-pose-analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="Analyze a tennis practice video with MediaPipe Pose.")
    analyze.add_argument("video", type=Path, help="Input video path.")
    analyze.add_argument("--output-dir", type=Path, help="Output directory. Default: outputs/<video-stem>.")
    analyze.add_argument("--sample-fps", type=positive_float, default=10.0, help="Frames per second to analyze.")
    analyze.add_argument("--start-seconds", type=non_negative_float, default=0.0, help="Start analyzing at N seconds.")
    analyze.add_argument("--max-seconds", type=non_negative_float, help="Analyze only the first N seconds.")
    analyze.add_argument("--representative-frames", type=int, default=12, help="Number of representative frames to save.")
    analyze.add_argument("--model-path", type=Path, default=Path(".models/pose_landmarker_lite.task"))
    analyze.add_argument("--download-model", action=argparse.BooleanOptionalAction, default=True)
    analyze.add_argument("--min-detection-confidence", type=confidence_float, default=0.5)
    analyze.add_argument("--min-presence-confidence", type=confidence_float, default=0.5)
    analyze.add_argument("--min-tracking-confidence", type=confidence_float, default=0.5)
    analyze.add_argument("--browser-compatible-video", action=argparse.BooleanOptionalAction, default=True)
    analyze.set_defaults(func=analyze_video)

    segment = subparsers.add_parser("segment", help="Generate timeline.csv and candidate segments from pose.csv.")
    segment.add_argument("output_dir", type=Path, help="Analyze output directory, for example outputs/my-kabeuchi.")
    segment.add_argument("--force", action="store_true", help="Overwrite existing segments.csv.")
    segment.set_defaults(func=segment_video)

    reps = subparsers.add_parser(
        "analyze-representatives",
        help="Run high-fps analysis for segments marked representative in segments.csv.",
    )
    reps.add_argument("output_dir", type=Path, help="Analyze output directory, for example outputs/my-kabeuchi.")
    reps.add_argument("--video", type=Path, required=True, help="Source video used to create the overview.")
    reps.add_argument("--select", action="append", help="Analyze a specific segment such as serve:1 or stroke:3.")
    reps.add_argument("--sample-fps", type=positive_float, default=30.0)
    reps.add_argument("--padding-seconds", type=non_negative_float, default=1.0)
    reps.add_argument("--representative-frames", type=int, default=8)
    reps.add_argument("--model-path", type=Path, default=Path(".models/pose_landmarker_lite.task"))
    reps.add_argument("--download-model", action=argparse.BooleanOptionalAction, default=True)
    reps.add_argument("--min-detection-confidence", type=confidence_float, default=0.5)
    reps.add_argument("--min-presence-confidence", type=confidence_float, default=0.5)
    reps.add_argument("--min-tracking-confidence", type=confidence_float, default=0.5)
    reps.add_argument("--browser-compatible-video", action=argparse.BooleanOptionalAction, default=True)
    reps.set_defaults(func=analyze_representatives)

    web = subparsers.add_parser("web", help="Open a local labeling web app for an analyze output directory.")
    web.add_argument("output_dir", type=Path, help="Analyze output directory, for example outputs/my-kabeuchi.")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--open-browser", action=argparse.BooleanOptionalAction, default=False)
    web.set_defaults(func=open_web)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
