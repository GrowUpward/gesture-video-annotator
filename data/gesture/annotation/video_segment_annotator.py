#!/usr/bin/env python3
"""Frame-accurate local web UI for gesture video segment annotation.

The tool stores the compact four-column CSV consumed by
``cut_segments_from_annotation_csv.py``. Annotation frame numbers are 1-based
and both endpoints are inclusive.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from collections import OrderedDict
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from urllib.parse import parse_qs, urlparse

VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4"}
DEFAULT_LABELS = [
    # Current authoritative class11 order from docs/gesture/DATASET.md and
    # data/gesture/pkl/build_training_pkl.py.
    "WAVE_IN",
    "WAVE_OUT",
    "FIVE",
    "CLICK",
    "ROTATE",
    "SLIDE_DOWN",
    "SLIDE_UP",
    "OK",
    "CURSOR",
    "GUN",
    "NONE",
]
LABEL_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")
PROJECT_FORMAT = "rightarm.video_segment_annotation"
PROJECT_VERSION = 2


@dataclass(frozen=True)
class PredictionModel:
    classifier_onnx: Path
    config_path: Path
    name: str
    localization_mode: str = "window_average"

    def unavailable_paths(self) -> list[str]:
        return [str(path) for path in (self.classifier_onnx, self.config_path)
                if not path.is_file()]


@dataclass(frozen=True)
class PredictionSettings:
    cache_dir: Path
    classifier_onnx: Path
    config_path: Path
    detector_onnx: Path
    person_pose_onnx: Path
    hand_pose_onnx: Path
    model_name: str
    device: str = "auto"
    model_variants: tuple[PredictionModel, ...] = ()

    def models(self) -> tuple[PredictionModel, ...]:
        return (PredictionModel(
            classifier_onnx=self.classifier_onnx,
            config_path=self.config_path,
            name=self.model_name,
        ), *self.model_variants)

    def model(self, name: str | None) -> PredictionModel:
        requested = name or self.model_name
        for model in self.models():
            if model.name == requested:
                return model
        raise ValueError(f"Unknown prediction model: {requested}")

    def common_unavailable_paths(self) -> list[str]:
        return [str(path) for path in (
            self.detector_onnx, self.person_pose_onnx, self.hand_pose_onnx)
                if not path.is_file()]

    def unavailable_paths(self) -> list[str]:
        return (self.common_unavailable_paths()
                + self.model(self.model_name).unavailable_paths())

    def public_dict(self) -> dict[str, Any]:
        common_unavailable = self.common_unavailable_paths()
        models = []
        for model in self.models():
            unavailable = common_unavailable + model.unavailable_paths()
            models.append({
                "name": model.name,
                "enabled": not unavailable,
                "unavailable_paths": unavailable,
                "default": model.name == self.model_name,
                "localization_mode": model.localization_mode,
            })
        return {
            "enabled": any(model["enabled"] for model in models),
            "unavailable_paths": self.unavailable_paths(),
            "cache_dir": str(self.cache_dir),
            "model": self.model_name,
            "models": models,
            "defaults": {
                "stride": 4,
                "threshold": 0.55,
                "merge_gap": 3,
                "min_frames": 4,
            },
        }


@dataclass(frozen=True)
class TrainingSettings:
    output_root: Path
    base_checkpoint: Path
    base_config: Path
    python_executable: str
    device: str = "cuda"
    gpu_device: str = "0"

    def unavailable_paths(self) -> list[str]:
        missing = [str(path) for path in (self.base_checkpoint,
                                          self.base_config)
                   if not path.is_file()]
        if (not self.output_root.is_dir()
                or not os.access(self.output_root, os.W_OK)):
            missing.append(str(self.output_root))
        if "/" in self.python_executable and not Path(
                self.python_executable).is_file():
            missing.append(self.python_executable)
        return missing

    def public_dict(self) -> dict[str, Any]:
        unavailable = self.unavailable_paths()
        return {
            "enabled": not unavailable,
            "unavailable_paths": unavailable,
            "output_root": str(self.output_root),
            "base_model": "EXP032",
            "defaults": {
                "epochs": 8,
                "negative_ratio": 2.0,
                "negative_margin": 0,
                "validation_fraction": 0.2,
                "stride": 4,
                "include_unlabeled_videos": False,
            },
        }


@dataclass(frozen=True)
class VideoInfo:
    id: int
    name: str
    relative_path: str
    path: str
    fps: float
    total_frames: int
    width: int
    height: int
    duration_seconds: float

    def public_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("path")
        return payload


def normalize_label(raw: str) -> str:
    """Return the canonical label spelling used by the gesture pipeline."""
    return re.sub(r"\s+", "_", str(raw).strip()).upper()


def find_video_paths(input_path: Path) -> tuple[Path, list[Path]]:
    """Resolve videos and put an explicitly requested file first.

    A file input includes its sibling videos so an annotator can switch files
    without restarting the service. A directory input is scanned recursively.
    """
    source = input_path.expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Video input does not exist: {source}")
    if source.is_file():
        if source.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Unsupported video extension: {source.suffix}")
        siblings = sorted(
            path for path in source.parent.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
            and path != source)
        return source.parent, [source, *siblings]
    paths = sorted(
        path for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"No videos found below: {source}")
    return source, paths


def include_video_directories(
    root: Path,
    paths: Sequence[Path],
    directories: Sequence[str],
) -> list[Path]:
    """Keep videos below selected relative directories within ``root``."""
    if not directories:
        return list(paths)
    prefixes: list[tuple[str, ...]] = []
    for raw_directory in directories:
        relative = Path(str(raw_directory).strip())
        if (relative.is_absolute() or not relative.parts
                or ".." in relative.parts):
            raise ValueError(
                "Included video directories must be non-empty paths relative "
                f"to the video root: {raw_directory!r}")
        target = root.joinpath(relative)
        if not target.is_dir():
            raise FileNotFoundError(
                f"Included video directory does not exist: {target}")
        prefixes.append(relative.parts)
    selected = []
    for path in paths:
        relative_parts = path.relative_to(root).parts
        if any(relative_parts[:len(prefix)] == prefix for prefix in prefixes):
            selected.append(path)
    if not selected:
        joined = ", ".join(str(Path(*prefix)) for prefix in prefixes)
        raise FileNotFoundError(
            f"No videos found in included directories: {joined}")
    return selected


def exclude_video_stems_in_directories(
    root: Path,
    paths: Sequence[Path],
    directories: Sequence[str],
) -> list[Path]:
    """Exclude videos whose filename stem appears below selected directories."""
    if not directories:
        return list(paths)
    excluded_stems: set[str] = set()
    for raw_directory in directories:
        relative = Path(str(raw_directory).strip())
        if (relative.is_absolute() or not relative.parts
                or ".." in relative.parts):
            raise ValueError(
                "Excluded stem directories must be non-empty paths relative "
                f"to the video root: {raw_directory!r}")
        target = root.joinpath(relative)
        if not target.is_dir():
            raise FileNotFoundError(
                f"Excluded stem directory does not exist: {target}")
        stems = {
            path.stem for path in target.rglob("*")
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        }
        if not stems:
            raise FileNotFoundError(
                f"No videos found in excluded stem directory: {target}")
        excluded_stems.update(stems)
    selected = [path for path in paths if path.stem not in excluded_stems]
    if not selected:
        raise FileNotFoundError(
            "All videos were removed by excluded stem directories")
    return selected


def ensure_unique_stems(paths: Sequence[Path]) -> None:
    """Reject stem collisions because the downstream CSV identifies by stem."""
    by_stem: dict[str, list[Path]] = {}
    for path in paths:
        by_stem.setdefault(path.stem, []).append(path)
    duplicates = {stem: items for stem, items in by_stem.items()
                  if len(items) > 1}
    if duplicates:
        detail = "; ".join(
            f"{stem}: {', '.join(str(path) for path in items)}"
            for stem, items in sorted(duplicates.items()))
        raise ValueError(
            "Video filename stems must be unique for compact CSV export. "
            f"Collisions: {detail}")


def select_uniform_segments(
    segments: Sequence[dict[str, Any]],
    videos: Sequence[VideoInfo],
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Select deterministic, evenly spaced segments in video/frame order."""
    if limit < 1:
        raise ValueError("Visualization sample limit must be positive")
    video_order = {video.name: index for index, video in enumerate(videos)}
    ordered = sorted(
        (dict(segment) for segment in segments),
        key=lambda segment: (
            video_order.get(str(segment.get("video_name", "")), len(videos)),
            int(segment.get("start_frame", 0)),
            int(segment.get("end_frame", 0)),
            str(segment.get("label", "")),
        ),
    )
    if len(ordered) <= limit:
        return ordered
    indices = [
        round(index * (len(ordered) - 1) / (limit - 1))
        for index in range(limit)
    ]
    return [ordered[index] for index in indices]


def encode_segment_mp4(video: VideoInfo, segment: dict[str, Any]) -> bytes:
    """Encode an exact inclusive frame range as a fragmented MP4 in memory."""
    start = int(segment["start_frame"])
    end = int(segment["end_frame"])
    if start < 1 or end < start or end > video.total_frames:
        raise ValueError(
            f"Invalid visualization range for {video.name}: {start}-{end}")
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", video.path,
        "-map", "0:v:0", "-an", "-sn",
        "-vf", f"trim=start_frame={start - 1}:end_frame={end},setpts=PTS-STARTPTS",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-threads", "1",
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-f", "mp4", "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Timed out encoding {video.name} frames {start}-{end}") from exc
    if completed.returncode != 0 or not completed.stdout:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg failed for {video.name} frames {start}-{end}: "
            f"{detail[-1000:]}")
    return completed.stdout


def probe_video_codec(path: Path) -> str:
    """Return the video codec without requiring ffprobe in portable builds."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        completed = subprocess.run(
            [
                ffprobe, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=30,
        )
        codec = completed.stdout.decode("utf-8", errors="replace").strip()
        if completed.returncode == 0 and codec:
            return codec.lower()

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Cannot inspect the video codec: ffprobe and OpenCV are unavailable"
        ) from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot inspect video codec for {path}")
    try:
        value = int(capture.get(cv2.CAP_PROP_FOURCC))
    finally:
        capture.release()
    fourcc = "".join(chr((value >> (8 * index)) & 0xff)
                     for index in range(4)).strip("\x00 ").lower()
    if fourcc in {"avc1", "avc3", "h264", "x264"}:
        return "h264"
    return fourcc or "unknown"


def ffmpeg_executable() -> str:
    """Resolve FFmpeg from PATH or the optional portable Python package."""
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "This video is not browser-compatible and FFmpeg is unavailable. "
            "Install imageio-ffmpeg or convert the video to H.264 MP4."
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_browser_video_mp4(path: Path) -> bytes:
    """Transcode one source video to browser-safe H.264 entirely in memory."""
    command = [
        ffmpeg_executable(), "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(path), "-map", "0:v:0", "-an", "-sn",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-threads", "1",
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        "-f", "mp4", "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Timed out transcoding browser video: {path}") from exc
    if completed.returncode != 0 or not completed.stdout:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg browser transcode failed for {path}: {detail[-1000:]}")
    return completed.stdout


def build_segment_visualization_html(
    videos: Sequence[VideoInfo],
    segments: Sequence[dict[str, Any]],
    sample_limit: int = 10,
    clip_encoder: Callable[[VideoInfo, dict[str, Any]], bytes] = encode_segment_mp4,
) -> bytes:
    """Build a standalone HTML gallery with uniformly sampled embedded clips."""
    sampled = select_uniform_segments(segments, videos, sample_limit)
    if not sampled:
        raise ValueError("No annotated segments are available for visualization")
    by_name = {video.name: video for video in videos}
    cards = []
    for index, segment in enumerate(sampled, start=1):
        video_name = str(segment["video_name"])
        video = by_name.get(video_name)
        if video is None:
            raise ValueError(f"Unknown visualization video: {video_name}")
        clip = base64.b64encode(clip_encoder(video, segment)).decode("ascii")
        start = int(segment["start_frame"])
        end = int(segment["end_frame"])
        frame_count = end - start + 1
        confidence = segment.get("confidence")
        confidence_text = (
            f" · 置信度 {float(confidence):.1%}"
            if confidence is not None else "")
        review_text = "已审" if segment.get("reviewed") else "待审"
        cards.append(f"""
        <article class="card">
          <video controls muted loop playsinline preload="metadata"
                 src="data:video/mp4;base64,{clip}"></video>
          <div class="body">
            <div class="row"><strong>样本 {index}/{len(sampled)}</strong><span class="label">{html.escape(str(segment['label']))}</span></div>
            <div class="name">{html.escape(video.relative_path)}</div>
            <div class="meta">帧 {start}–{end} · {frame_count} 帧 · {video.fps:.3f} fps</div>
            <div class="meta">来源 {html.escape(str(segment.get('source', 'manual')))} · {review_text}{confidence_text}</div>
          </div>
        </article>""")
    generated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    document = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>手势标注区间抽样可视化</title>
  <style>
    :root {{ color-scheme: dark; font-family: Inter, system-ui, sans-serif; background: #0b1016; color: #e7edf2; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 28px; }}
    header {{ max-width: 1440px; margin: 0 auto 22px; }}
    h1 {{ margin: 0 0 8px; font-size: 24px; }}
    header p {{ margin: 4px 0; color: #94a6b5; }}
    .grid {{ max-width: 1440px; margin: auto; display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; }}
    .card {{ overflow: hidden; border: 1px solid #273542; border-radius: 12px; background: #131c24; box-shadow: 0 10px 28px #0005; }}
    video {{ display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: contain; background: #000; }}
    .body {{ padding: 13px 15px 15px; }}
    .row {{ display: flex; align-items: center; justify-content: space-between; gap: 12px; }}
    .label {{ border-radius: 999px; padding: 3px 9px; color: #06140f; background: #63d5a5; font-size: 12px; font-weight: 750; }}
    .name {{ margin-top: 10px; font: 12px/1.45 ui-monospace, monospace; overflow-wrap: anywhere; color: #c5d2dc; }}
    .meta {{ margin-top: 6px; color: #8fa2b2; font-size: 12px; }}
  </style>
</head>
<body>
  <header>
    <h1>手势标注区间抽样可视化</h1>
    <p>从 {len(segments)} 个标注区间中按视频与帧顺序均匀抽取 {len(sampled)} 个。</p>
    <p>生成时间：{generated_at} · 视频已嵌入，本文件可离线打开。</p>
  </header>
  <main class="grid">{''.join(cards)}</main>
</body>
</html>
"""
    return document.encode("utf-8")


def probe_video(video_id: int, root: Path, path: Path) -> VideoInfo:
    """Read stable video metadata with the same OpenCV stack as the cutter."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required. Run this tool in the gesture/openmmlab "
            "environment where `import cv2` succeeds.") from exc

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV cannot open video: {path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid FPS ({fps!r}) in video: {path}")
    if total_frames <= 0 or width <= 0 or height <= 0:
        raise ValueError(
            f"Invalid video metadata frames={total_frames}, size={width}x{height}: {path}"
        )
    return VideoInfo(
        id=video_id,
        name=path.stem,
        relative_path=path.relative_to(root).as_posix(),
        path=str(path),
        fps=fps,
        total_frames=total_frames,
        width=width,
        height=height,
        duration_seconds=total_frames / fps,
    )


def validate_segments(raw_segments: Iterable[dict[str, Any]],
                      videos: Sequence[VideoInfo]
                      ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize segments and return non-fatal overlap warnings."""
    by_id = {video.id: video for video in videos}
    clean: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int, str]] = set()
    for row_number, raw in enumerate(raw_segments, start=1):
        try:
            video_id = int(raw["video_id"])
            start = int(raw["start_frame"])
            end = int(raw["end_frame"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Segment {row_number} has invalid numeric fields") from exc
        video = by_id.get(video_id)
        if video is None:
            raise ValueError(f"Segment {row_number} references unknown video {video_id}")
        label = normalize_label(raw.get("label", ""))
        if not LABEL_PATTERN.fullmatch(label):
            raise ValueError(
                f"Segment {row_number} has invalid label {label!r}; use A-Z, 0-9 and _"
            )
        if start < 1 or end < start or end > video.total_frames:
            raise ValueError(
                f"Segment {row_number} has invalid range {start}-{end}; "
                f"{video.name} contains frames 1-{video.total_frames}")
        key = (video_id, start, end, label)
        if key in seen:
            raise ValueError(
                f"Segment {row_number} duplicates {video.name} {start}-{end} {label}"
            )
        seen.add(key)
        clean.append({
            "id": str(raw.get("id") or f"segment-{row_number}"),
            "video_id": video_id,
            "video_name": video.name,
            "start_frame": start,
            "end_frame": end,
            "label": label,
            "source": str(raw.get("source") or "manual"),
            "reviewed": bool(raw.get(
                "reviewed", str(raw.get("source") or "manual") != "model")),
        })
        confidence = raw.get("confidence")
        if confidence is not None:
            try:
                confidence = float(confidence)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Segment {row_number} has invalid confidence") from exc
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(
                    f"Segment {row_number} confidence must be in 0-1")
            clean[-1]["confidence"] = round(confidence, 6)
        if raw.get("model"):
            clean[-1]["model"] = str(raw["model"])[:256]

    clean.sort(key=lambda item: (item["video_id"], item["start_frame"],
                                 item["end_frame"], item["label"]))
    warnings: list[dict[str, Any]] = []
    grouped: dict[int, list[dict[str, Any]]] = {}
    for segment in clean:
        grouped.setdefault(segment["video_id"], []).append(segment)
    for video_id, items in grouped.items():
        active: list[dict[str, Any]] = []
        for current in items:
            active = [item for item in active
                      if item["end_frame"] >= current["start_frame"]]
            for previous in active:
                warnings.append({
                    "type": "overlap",
                    "video_id": video_id,
                    "first_id": previous["id"],
                    "second_id": current["id"],
                    "message": (
                        f"{previous['video_name']}: "
                        f"{previous['start_frame']}-{previous['end_frame']} "
                        f"({previous['label']}) overlaps "
                        f"{current['start_frame']}-{current['end_frame']} "
                        f"({current['label']})"),
                })
            active.append(current)
    return clean, warnings


def write_annotation_files(csv_path: Path, project_path: Path,
                           videos: Sequence[VideoInfo], labels: Sequence[str],
                           segments: Sequence[dict[str, Any]]) -> None:
    """Atomically write downstream CSV and resumable project JSON."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    project_path.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = csv_path.with_name(csv_path.name + ".tmp")
    with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_name", "start_frame", "end_frame", "label"])
        for segment in segments:
            writer.writerow([
                segment["video_name"], segment["start_frame"],
                segment["end_frame"], segment["label"]
            ])
        handle.flush()
        os.fsync(handle.fileno())
    csv_tmp.replace(csv_path)

    project = {
        "format": PROJECT_FORMAT,
        "version": PROJECT_VERSION,
        "frame_base": 1,
        "end_frame_inclusive": True,
        "csv_path": str(csv_path),
        "videos": [{
            "id": video.id,
            "name": video.name,
            "relative_path": video.relative_path,
            "fps": video.fps,
            "total_frames": video.total_frames,
            "width": video.width,
            "height": video.height,
        } for video in videos],
        "labels": list(labels),
        "segments": list(segments),
    }
    project_tmp = project_path.with_name(project_path.name + ".tmp")
    with project_tmp.open("w", encoding="utf-8") as handle:
        json.dump(project, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    project_tmp.replace(project_path)


def load_existing_segments(csv_path: Path, project_path: Path,
                           videos: Sequence[VideoInfo]) -> list[dict[str, Any]]:
    """Resume from project JSON, or import an existing compact CSV."""
    by_name = {video.name: video for video in videos}
    if project_path.exists():
        payload = json.loads(project_path.read_text(encoding="utf-8"))
        if payload.get("format") != PROJECT_FORMAT:
            raise ValueError(f"Unsupported project file: {project_path}")
        raw_segments = []
        for item in payload.get("segments", []):
            name = str(item.get("video_name", ""))
            video = by_name.get(name)
            if video is None:
                raise ValueError(
                    f"Project references video {name!r}, absent from current input")
            raw_segments.append({**item, "video_id": video.id})
        return validate_segments(raw_segments, videos)[0]
    if not csv_path.exists():
        return []

    raw_segments: list[dict[str, Any]] = []
    current_video = ""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for row_number, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            cells = [cell.strip() for cell in row]
            if row_number == 1 and cells[0].lower() in {"video", "video_name"}:
                continue
            if len(cells) < 4:
                raise ValueError(f"CSV row {row_number} has fewer than four columns")
            current_video = Path(cells[0]).stem if cells[0] else current_video
            video = by_name.get(current_video)
            if video is None:
                raise ValueError(
                    f"CSV row {row_number} references video {current_video!r}, "
                    "absent from current input")
            raw_segments.append({
                "id": f"imported-{row_number}",
                "video_id": video.id,
                "start_frame": cells[1],
                "end_frame": cells[2],
                "label": cells[3],
            })
    return validate_segments(raw_segments, videos)[0]


class AnnotationApplication:
    def __init__(self, videos: Sequence[VideoInfo], labels: Sequence[str],
                 csv_path: Path, project_path: Path, static_path: Path,
                 prediction: PredictionSettings | None = None,
                 training: TrainingSettings | None = None,
                 annotation_only: bool = False):
        self.videos = list(videos)
        self.labels = list(dict.fromkeys(normalize_label(label)
                                         for label in labels))
        self.csv_path = csv_path
        self.project_path = project_path
        self.static_path = static_path
        self.prediction = prediction
        self.training = training
        self.annotation_only = annotation_only
        self.lock = threading.Lock()
        self.browser_video_lock = threading.Lock()
        self.browser_video_cache: OrderedDict[str, bytes] = OrderedDict()
        self.browser_video_cache_bytes = 0
        self.browser_video_cache_limit = 128 * 1024 * 1024
        self.browser_video_codecs: dict[str, str] = {}
        self.prediction_jobs: dict[int, dict[str, Any]] = {}
        self.training_job: dict[str, Any] = {
            "status": "idle",
            "stage": "idle",
            "progress": 0.0,
            "message": "尚未启动批次训练",
        }
        self.trained_prediction_models: dict[str, PredictionModel] = {}
        self.segments = load_existing_segments(csv_path, project_path,
                                               self.videos)
        for label in (segment["label"] for segment in self.segments):
            if label not in self.labels:
                self.labels.append(label)
        self._load_completed_training_models()

    def _load_completed_training_models(self) -> None:
        if self.training is None or not self.training.output_root.is_dir():
            return
        for result_path in sorted(
                self.training.output_root.glob("*/run/result.json")):
            try:
                payload = json.loads(result_path.read_text(encoding="utf-8"))
                model = PredictionModel(
                    classifier_onnx=Path(payload["model_onnx"]).resolve(),
                    config_path=Path(payload["config_path"]).resolve(),
                    name=str(payload["model_name"]),
                    localization_mode=str(payload.get(
                        "localization_mode", "window_average")),
                )
                if not model.unavailable_paths():
                    self.trained_prediction_models[model.name] = model
            except (KeyError, TypeError, ValueError, OSError,
                    json.JSONDecodeError):
                traceback.print_exc()

    def _prediction_public_dict(self) -> dict[str, Any]:
        if self.prediction is None:
            return {"enabled": False}
        payload = self.prediction.public_dict()
        existing = {item["name"] for item in payload["models"]}
        for model in self.trained_prediction_models.values():
            if model.name in existing:
                continue
            unavailable = (self.prediction.common_unavailable_paths()
                           + model.unavailable_paths())
            payload["models"].append({
                "name": model.name,
                "enabled": not unavailable,
                "unavailable_paths": unavailable,
                "default": False,
                "batch_adapted": True,
                "localization_mode": model.localization_mode,
            })
            payload["enabled"] = payload["enabled"] or not unavailable
        return payload

    def _prediction_model(self, name: str | None) -> PredictionModel:
        if self.prediction is None:
            raise RuntimeError("Model prediction is disabled")
        requested = name or self.prediction.model_name
        if requested in self.trained_prediction_models:
            return self.trained_prediction_models[requested]
        return self.prediction.model(requested)

    def bootstrap(self) -> dict[str, Any]:
        return {
            "videos": [video.public_dict() for video in self.videos],
            "labels": self.labels,
            "segments": self.segments,
            "csv_path": str(self.csv_path),
            "project_path": str(self.project_path),
            "frame_base": 1,
            "end_frame_inclusive": True,
            "annotation_only": self.annotation_only,
            "prediction": self._prediction_public_dict(),
            "training": (self.training.public_dict()
                         if self.training else {"enabled": False}),
            "training_job": self.training_status(),
            "prediction_jobs": {
                str(video_id): dict(job)
                for video_id, job in self.prediction_jobs.items()
            },
        }

    def prediction_status(self, video_id: int) -> dict[str, Any]:
        if not any(video.id == video_id for video in self.videos):
            raise ValueError(f"Unknown video id: {video_id}")
        with self.lock:
            job = dict(self.prediction_jobs.get(video_id, {
                "status": "idle",
                "stage": "idle",
                "progress": 0.0,
                "message": "尚未运行模型预测",
            }))
        return {"ok": True, "video_id": video_id, **job}

    def start_prediction(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.prediction is None:
            raise RuntimeError("Model prediction is disabled")
        if self.training_job.get("status") == "running":
            raise RuntimeError("Batch training is running; prediction is paused")
        model = self._prediction_model(
            str(payload.get("model") or self.prediction.model_name))
        unavailable = (self.prediction.common_unavailable_paths()
                       + model.unavailable_paths())
        if unavailable:
            raise FileNotFoundError(
                "Prediction dependencies are missing: " + ", ".join(unavailable))
        video_id = int(payload.get("video_id", -1))
        video = next((item for item in self.videos if item.id == video_id), None)
        if video is None:
            raise ValueError(f"Unknown video id: {video_id}")
        parameters = {
            "stride": int(payload.get("stride", 4)),
            "threshold": float(payload.get("threshold", 0.55)),
            "merge_gap": int(payload.get("merge_gap", 3)),
            "min_frames": int(payload.get("min_frames", 4)),
        }
        if not 1 <= parameters["stride"] <= 16:
            raise ValueError("stride must be in 1-16")
        if not 0 <= parameters["threshold"] <= 1:
            raise ValueError("threshold must be in 0-1")
        if parameters["merge_gap"] < 0 or parameters["min_frames"] < 1:
            raise ValueError("merge_gap/min_frames are invalid")
        with self.lock:
            if any(job.get("status") == "running"
                   for job in self.prediction_jobs.values()):
                raise RuntimeError("Another model prediction is already running")
            job_id = f"prediction-{video_id}-{time.time_ns()}"
            self.prediction_jobs[video_id] = {
                "job_id": job_id,
                "status": "running",
                "stage": "starting",
                "progress": 0.0,
                "message": "正在初始化模型预测",
                "parameters": parameters,
                "model": model.name,
            }
        thread = threading.Thread(
            target=self._run_prediction,
            args=(video, job_id, parameters, model),
            name=f"gesture-prediction-{video_id}",
            daemon=True,
        )
        thread.start()
        return self.prediction_status(video_id)

    def _run_prediction(self, video: VideoInfo, job_id: str,
                        parameters: dict[str, Any],
                        model: PredictionModel) -> None:
        from data.gesture.annotation.gesture_model_predictor import predict_video

        assert self.prediction is not None

        def progress(stage: str, value: float, message: str) -> None:
            with self.lock:
                job = self.prediction_jobs.get(video.id)
                if job and job.get("job_id") == job_id:
                    job.update(stage=stage, progress=value, message=message)

        try:
            result = predict_video(
                Path(video.path),
                self.prediction.cache_dir,
                classifier_onnx=model.classifier_onnx,
                config_path=model.config_path,
                detector_onnx=self.prediction.detector_onnx,
                person_pose_onnx=self.prediction.person_pose_onnx,
                hand_pose_onnx=self.prediction.hand_pose_onnx,
                model_name=model.name,
                localization_mode=model.localization_mode,
                device=self.prediction.device,
                progress=progress,
                **parameters,
            )
            with self.lock:
                job = self.prediction_jobs.get(video.id)
                if job and job.get("job_id") == job_id:
                    job.update(
                        status="complete",
                        stage="complete",
                        progress=1.0,
                        message=f"预测完成：{len(result['segments'])} 个候选区间",
                        result=result,
                    )
        except Exception as exc:  # prediction errors must stay visible in UI
            traceback.print_exc()
            with self.lock:
                job = self.prediction_jobs.get(video.id)
                if job and job.get("job_id") == job_id:
                    job.update(
                        status="error",
                        stage="error",
                        message=f"{type(exc).__name__}: {exc}",
                        error=str(exc),
                    )

    @staticmethod
    def _training_options(payload: dict[str, Any]) -> dict[str, Any]:
        options = {
            "epochs": int(payload.get("epochs", 8)),
            "stride": int(payload.get("stride", 4)),
            "negative_margin": int(payload.get("negative_margin", 0)),
            "negative_ratio": float(payload.get("negative_ratio", 2.0)),
            "validation_fraction": float(
                payload.get("validation_fraction", 0.2)),
            "seed": 42,
            "include_unlabeled_videos": bool(
                payload.get("include_unlabeled_videos", False)),
        }
        if not 5 <= options["epochs"] <= 10:
            raise ValueError("epochs must be in 5-10")
        return options

    def _training_snapshot(self, options: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            segments = [dict(segment) for segment in self.segments]
        return {
            "format": "rightarm.video_annotator_batch_training",
            "version": 1,
            "videos": [{**video.public_dict(), "path": video.path}
                       for video in self.videos],
            "segments": segments,
            "options": options,
        }

    def training_preflight(self, payload: dict[str, Any] | None = None
                           ) -> dict[str, Any]:
        if self.training is None or self.prediction is None:
            raise RuntimeError("Batch training is disabled")
        unavailable = (self.training.unavailable_paths()
                       + self.prediction.common_unavailable_paths())
        if unavailable:
            raise FileNotFoundError(
                "Training dependencies are missing: " + ", ".join(unavailable))
        from data.gesture.annotation.batch_adaptation import preflight_report

        options = self._training_options(payload or {})
        snapshot = self._training_snapshot(options)
        plan_options = dict(options)
        epochs = plan_options.pop("epochs")
        report = preflight_report(
            snapshot["videos"], snapshot["segments"],
            self.training.output_root, epochs=epochs, **plan_options)
        return {"ok": True, **report}

    def training_status(self) -> dict[str, Any]:
        with self.lock:
            job = dict(self.training_job)
        progress_path = job.get("progress_path")
        if job.get("status") == "running" and progress_path:
            try:
                progress = json.loads(
                    Path(progress_path).read_text(encoding="utf-8"))
                job.update({key: progress[key] for key in (
                    "stage", "progress", "message") if key in progress})
            except (OSError, json.JSONDecodeError):
                pass
        job["completed_models"] = sorted(self.trained_prediction_models)
        return {"ok": True, **job}

    def start_training(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.training is None or self.prediction is None:
            raise RuntimeError("Batch training is disabled")
        from data.gesture.annotation.batch_adaptation import MODEL_NAME_PATTERN

        options = self._training_options(payload)
        preflight = self.training_preflight(options)
        if payload.get("confirmation_token") != preflight["confirmation_token"]:
            raise ValueError("Training preflight changed; confirm the latest report")
        model_name = str(payload.get("model_name") or (
            "batch-" + time.strftime("%Y%m%d-%H%M%S")))
        if not MODEL_NAME_PATTERN.fullmatch(model_name):
            raise ValueError(
                "model_name must use letters, numbers, dot, underscore or dash")
        existing_names = {model.name for model in self.prediction.models()}
        existing_names.update(self.trained_prediction_models)
        if model_name in existing_names:
            raise ValueError(f"Prediction model already exists: {model_name}")
        snapshot = self._training_snapshot(options)
        with self.lock:
            if self.training_job.get("status") == "running":
                raise RuntimeError("Another batch training job is already running")
            if any(job.get("status") == "running"
                   for job in self.prediction_jobs.values()):
                raise RuntimeError(
                    "Wait for the current prediction job before training")
            job_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{model_name}"
            job_dir = self.training.output_root / job_id
            if job_dir.exists():
                raise FileExistsError(job_dir)
            job_dir.mkdir(parents=False)
            run_dir = job_dir / "run"
            snapshot_path = job_dir / "snapshot.json"
            snapshot_path.write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
            self.training_job = {
                "job_id": job_id,
                "status": "running",
                "stage": "queued",
                "progress": 0.0,
                "message": "训练任务已提交",
                "model_name": model_name,
                "output_dir": str(job_dir),
                "progress_path": str(run_dir / "progress.json"),
                "preflight": preflight,
            }
        thread = threading.Thread(
            target=self._run_training_job,
            args=(job_id, model_name, snapshot_path, run_dir, options),
            name=f"gesture-batch-training-{job_id}",
            daemon=True,
        )
        thread.start()
        return self.training_status()

    def _run_training_job(self, job_id: str, model_name: str,
                          snapshot_path: Path, run_dir: Path,
                          options: dict[str, Any]) -> None:
        assert self.training is not None
        assert self.prediction is not None
        command = [
            self.training.python_executable, "-m",
            "data.gesture.annotation.batch_adaptation",
            "--snapshot", str(snapshot_path),
            "--output-dir", str(run_dir),
            "--cache-dir", str(self.prediction.cache_dir),
            "--base-checkpoint", str(self.training.base_checkpoint),
            "--base-config", str(self.training.base_config),
            "--detector-onnx", str(self.prediction.detector_onnx),
            "--person-pose-onnx", str(self.prediction.person_pose_onnx),
            "--hand-pose-onnx", str(self.prediction.hand_pose_onnx),
            "--model-name", model_name,
            "--epochs", str(options["epochs"]),
            "--device", self.training.device,
            "--gpu-device", self.training.gpu_device,
            "--python", self.training.python_executable,
        ]
        log_path = snapshot_path.parent / "launcher.log"
        try:
            with log_path.open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                               check=True, cwd=Path(__file__).resolve().parents[3])
            result = json.loads(
                (run_dir / "result.json").read_text(encoding="utf-8"))
            model = PredictionModel(
                classifier_onnx=Path(result["model_onnx"]).resolve(),
                config_path=Path(result["config_path"]).resolve(),
                name=str(result["model_name"]),
                localization_mode=str(result.get(
                    "localization_mode", "center_anchor")),
            )
            unavailable = model.unavailable_paths()
            if unavailable:
                raise FileNotFoundError(", ".join(unavailable))
            with self.lock:
                if self.training_job.get("job_id") == job_id:
                    self.trained_prediction_models[model.name] = model
                    self.training_job.update(
                        status="complete", stage="complete", progress=1.0,
                        message=f"训练完成：{model.name}", result=result)
        except Exception as exc:
            traceback.print_exc()
            tail = ""
            try:
                tail = "\n".join(log_path.read_text(
                    encoding="utf-8", errors="replace").splitlines()[-20:])
            except OSError:
                pass
            with self.lock:
                if self.training_job.get("job_id") == job_id:
                    self.training_job.update(
                        status="error", stage="error", progress=1.0,
                        message=f"{type(exc).__name__}: {exc}",
                        error=str(exc), log_tail=tail)

    def save(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_segments = payload.get("segments")
        if not isinstance(raw_segments, list):
            raise ValueError("Request field `segments` must be a list")
        clean, warnings = validate_segments(raw_segments, self.videos)
        requested_labels = payload.get("labels", self.labels)
        if not isinstance(requested_labels, list):
            raise ValueError("Request field `labels` must be a list")
        labels = list(dict.fromkeys(
            normalize_label(label) for label in requested_labels
            if normalize_label(label)))
        for label in labels:
            if not LABEL_PATTERN.fullmatch(label):
                raise ValueError(f"Invalid label: {label!r}")
        for segment in clean:
            if segment["label"] not in labels:
                labels.append(segment["label"])
        with self.lock:
            write_annotation_files(self.csv_path, self.project_path,
                                   self.videos, labels, clean)
            self.segments = clean
            self.labels = labels
        return {
            "ok": True,
            "segments": clean,
            "labels": labels,
            "warnings": warnings,
            "csv_path": str(self.csv_path),
            "project_path": str(self.project_path),
        }

    def visualization_html(self, sample_limit: int = 10) -> bytes:
        with self.lock:
            segments = [dict(segment) for segment in self.segments]
        return build_segment_visualization_html(
            self.videos, segments, sample_limit=sample_limit)

    def browser_video_source(self, video_id: int) -> tuple[Path | None, bytes | None]:
        video = next((item for item in self.videos if item.id == video_id), None)
        if video is None:
            raise ValueError(f"Unknown video id: {video_id}")
        path = Path(video.path)
        stat = path.stat()
        cache_key = f"{path}:{stat.st_size}:{stat.st_mtime_ns}"
        with self.browser_video_lock:
            codec = self.browser_video_codecs.get(cache_key)
            if codec is None:
                codec = probe_video_codec(path)
                self.browser_video_codecs[cache_key] = codec
            if codec == "h264":
                return path, None
            cached = self.browser_video_cache.pop(cache_key, None)
            if cached is not None:
                self.browser_video_cache[cache_key] = cached
                return None, cached
            encoded = encode_browser_video_mp4(path)
            if len(encoded) <= self.browser_video_cache_limit:
                while (self.browser_video_cache and
                       self.browser_video_cache_bytes + len(encoded) >
                       self.browser_video_cache_limit):
                    _, removed = self.browser_video_cache.popitem(last=False)
                    self.browser_video_cache_bytes -= len(removed)
                self.browser_video_cache[cache_key] = encoded
                self.browser_video_cache_bytes += len(encoded)
            return None, encoded

    def read_frame_jpeg(self, video_id: int, frame_number: int) -> bytes:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV is required to decode frames") from exc
        video = next((item for item in self.videos if item.id == video_id), None)
        if video is None:
            raise ValueError(f"Unknown video id: {video_id}")
        if not 1 <= frame_number <= video.total_frames:
            raise ValueError(
                f"Frame {frame_number} outside 1-{video.total_frames}")
        capture = cv2.VideoCapture(video.path)
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video.relative_path}")
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok or frame is None:
            raise ValueError(
                f"Cannot decode {video.relative_path} frame {frame_number}")
        ok, encoded = cv2.imencode(".jpg", frame,
                                  [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError(f"Cannot JPEG-encode frame {frame_number}")
        return encoded.tobytes()


def warm_prediction_runtime(settings: PredictionSettings) -> None:
    """Load the classifier in the background before the first UI request."""
    if settings.unavailable_paths():
        return
    try:
        from data.gesture.annotation.gesture_model_predictor import (
            warm_classifier_runtime, warm_keypoint_runtime)

        warm_classifier_runtime(
            settings.classifier_onnx,
            settings.config_path,
            settings.device,
        )
        warm_keypoint_runtime(
            settings.detector_onnx,
            settings.person_pose_onnx,
            settings.hand_pose_onnx,
            settings.device,
        )
        print("prediction_runtime=ready", flush=True)
    except Exception:
        print("prediction_runtime=error", flush=True)
        traceback.print_exc()


class AnnotationRequestHandler(BaseHTTPRequestHandler):
    server_version = "RightArmVideoAnnotator/1.0"

    @property
    def app(self) -> AnnotationApplication:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[http] {self.address_string()} {fmt % args}")

    def _send_bytes(self, data: bytes, content_type: str,
                    status: HTTPStatus = HTTPStatus.OK,
                    headers: dict[str, str] | None = None) -> None:
        self.send_response(status.value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: dict[str, Any],
                   status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send_bytes(
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8", status)

    def _send_error_json(self, error: Exception,
                         status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        self._send_json({"ok": False, "error": str(error)}, status)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/":
                self._send_bytes(self.app.static_path.read_bytes(),
                                 "text/html; charset=utf-8",
                                 headers={"Cache-Control": "no-store"})
                return
            if parsed.path == "/api/bootstrap":
                self._send_json(self.app.bootstrap())
                return
            if parsed.path == "/api/prediction":
                query = parse_qs(parsed.query)
                video_id = int(query.get("video_id", [""])[0])
                self._send_json(self.app.prediction_status(video_id))
                return
            if parsed.path == "/api/training":
                self._send_json(self.app.training_status())
                return
            if parsed.path == "/api/export.csv":
                if not self.app.csv_path.exists():
                    raise FileNotFoundError(
                        "Save at least once before downloading the CSV")
                self._send_bytes(
                    self.app.csv_path.read_bytes(),
                    "text/csv; charset=utf-8",
                    headers={
                        "Content-Disposition":
                        'attachment; filename="annotations.csv"',
                        "Cache-Control": "no-store",
                    },
                )
                return
            if parsed.path in {
                    "/api/visualization.html",
                    "/api/export-visualization.html"}:
                visualization = self.app.visualization_html(sample_limit=10)
                headers = {"Cache-Control": "no-store"}
                if parsed.path == "/api/export-visualization.html":
                    headers["Content-Disposition"] = (
                        'attachment; filename="gesture-segments-sample.html"')
                self._send_bytes(
                    visualization,
                    "text/html; charset=utf-8",
                    headers=headers,
                )
                return
            if parsed.path == "/api/frame":
                query = parse_qs(parsed.query)
                video_id = int(query.get("video_id", [""])[0])
                frame = int(query.get("frame", [""])[0])
                jpeg = self.app.read_frame_jpeg(video_id, frame)
                self._send_bytes(jpeg, "image/jpeg", headers={
                    "Cache-Control": "private, max-age=3600"
                })
                return
            if parsed.path.startswith("/api/video-compatible/"):
                video_id = int(parsed.path.rsplit("/", 1)[1])
                path, data = self.app.browser_video_source(video_id)
                if data is not None:
                    self._serve_video_bytes(data)
                elif path is not None:
                    self._serve_video(path)
                else:
                    raise RuntimeError("Browser video source is unavailable")
                return
            if parsed.path.startswith("/api/video/"):
                video_id = int(parsed.path.rsplit("/", 1)[1])
                video = next((item for item in self.app.videos
                              if item.id == video_id), None)
                if video is None:
                    raise ValueError(f"Unknown video id: {video_id}")
                self._serve_video(Path(video.path))
                return
            self._send_error_json(FileNotFoundError(parsed.path),
                                  HTTPStatus.NOT_FOUND)
        except (ValueError, OSError, RuntimeError) as exc:
            self._send_error_json(exc)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path not in {
                "/api/save", "/api/predict", "/api/training/preflight",
                "/api/train"}:
            self._send_error_json(FileNotFoundError(parsed.path),
                                  HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 10 * 1024 * 1024:
                raise ValueError("Invalid request body size")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
            if parsed.path == "/api/save":
                result = self.app.save(payload)
            elif parsed.path == "/api/predict":
                result = self.app.start_prediction(payload)
            elif parsed.path == "/api/training/preflight":
                result = self.app.training_preflight(payload)
            else:
                result = self.app.start_training(payload)
            self._send_json(result)
        except (json.JSONDecodeError, ValueError, OSError, RuntimeError) as exc:
            self._send_error_json(exc)

    def _serve_video(self, path: Path) -> None:
        size = path.stat().st_size
        start, end = 0, size - 1
        status = HTTPStatus.OK
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match or (not match.group(1) and not match.group(2)):
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            if not match.group(1):
                suffix_length = int(match.group(2))
                if suffix_length <= 0:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                start = max(0, size - suffix_length)
            elif match.group(1):
                start = int(match.group(1))
            if match.group(2):
                if match.group(1):
                    end = int(match.group(2))
            if start > end or start >= size:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            end = min(end, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        content_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
        self.send_response(status.value)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status is HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                block = handle.read(min(1024 * 1024, remaining))
                if not block:
                    break
                self.wfile.write(block)
                remaining -= len(block)

    def _serve_video_bytes(self, data: bytes) -> None:
        size = len(data)
        start, end = 0, size - 1
        status = HTTPStatus.OK
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match or (not match.group(1) and not match.group(2)):
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            if not match.group(1):
                suffix_length = int(match.group(2))
                if suffix_length <= 0:
                    self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    return
                start = max(0, size - suffix_length)
            else:
                start = int(match.group(1))
            if match.group(2) and match.group(1):
                end = int(match.group(2))
            if start > end or start >= size:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            end = min(end, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT
        payload = data[start:end + 1]
        self.send_response(status.value)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "private, max-age=3600")
        if status is HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        self.wfile.write(payload)


def parse_prediction_model_variant(spec: str) -> PredictionModel:
    """Parse NAME=MODEL_ONNX::CONFIG for a selectable prediction model."""
    name, separator, paths = spec.partition("=")
    classifier, path_separator, config = paths.partition("::")
    name = name.strip()
    if not separator or not path_separator or not name or not classifier or not config:
        raise argparse.ArgumentTypeError(
            "model variant must be NAME=MODEL_ONNX::CONFIG")
    return PredictionModel(
        classifier_onnx=Path(classifier).expanduser().resolve(),
        config_path=Path(config).expanduser().resolve(),
        name=name,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch a local frame-accurate gesture video annotator.")
    parser.add_argument(
        "--video",
        required=True,
        type=Path,
        help=(
            "A video file or directory. File input also loads sibling videos; "
            "directory input is scanned recursively."),
    )
    parser.add_argument(
        "--include-video-directory",
        action="append",
        default=[],
        help=(
            "Only load videos below this directory relative to --video. "
            "Repeat the option to include multiple directories."),
    )
    parser.add_argument(
        "--exclude-video-stems-in-directory",
        action="append",
        default=[],
        help=(
            "Exclude videos whose filename stem occurs below this directory "
            "relative to --video. Repeat for multiple directories."),
    )
    parser.add_argument(
        "--output-csv",
        required=True,
        type=Path,
        help="Explicit persistent path for the compact annotation CSV.",
    )
    parser.add_argument(
        "--project-json",
        type=Path,
        help="Resume-state JSON path. Default: <output-csv>.project.json",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=DEFAULT_LABELS,
        help="Allowed/suggested labels. Free-form valid labels may be added in UI.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    resolved_file = Path(__file__).resolve()
    repo_root = (resolved_file.parents[3]
                 if len(resolved_file.parents) > 3 else Path.cwd())
    parser.add_argument(
        "--prediction-cache-dir",
        type=Path,
        help="Persistent prediction cache. Default: <output-csv>.prediction_cache",
    )
    parser.add_argument("--model-onnx", type=Path)
    parser.add_argument("--prediction-config", type=Path)
    parser.add_argument("--prediction-model-name")
    parser.add_argument(
        "--prediction-model-variant",
        action="append",
        default=[],
        type=parse_prediction_model_variant,
        metavar="NAME=MODEL_ONNX::CONFIG",
        help=("Register another model in the UI model selector. Repeat this "
              "option for multiple models."),
    )
    parser.add_argument("--detector-onnx", type=Path)
    parser.add_argument("--person-pose-onnx", type=Path)
    parser.add_argument("--hand-pose-onnx", type=Path)
    parser.add_argument("--predict-device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    parser.add_argument("--disable-model-prediction", action="store_true")
    parser.add_argument(
        "--annotation-only",
        action="store_true",
        help=("Run the portable manual-annotation UI without importing model "
              "prediction or training code."),
    )
    parser.add_argument(
        "--training-output-root",
        type=Path,
        help=("Explicit persistent root for batch-adaptation jobs. Training is "
              "disabled when omitted."),
    )
    parser.add_argument("--training-base-checkpoint", type=Path)
    parser.add_argument(
        "--training-base-config",
        type=Path,
        default=(repo_root / "training/gesture/configs/"
                 "stgcn_hand21-rgb-bs64-b2-colorjitter-rgb256-"
                 "e0v3-ft-replay10-clean14-rawframe-11cls.py"),
    )
    parser.add_argument("--training-python", default=sys.executable)
    parser.add_argument("--training-device", choices=("cpu", "cuda"),
                        default="cuda")
    parser.add_argument("--training-gpu-device", default="0")
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the annotator URL in the default browser after launch.",
    )
    return parser.parse_args(argv)


def prediction_default_paths(repo_root: Path) -> dict[str, Path]:
    """Load repository model defaults only when prediction is requested."""
    from data.gesture.annotation.gesture_model_predictor import (
        DEFAULT_CLASSIFIER_ONNX, DEFAULT_CONFIG)
    from data.gesture.keypoints.extract_rtm_kpts_from_prepared_clips import (
        DEFAULT_DET_ONNX, DEFAULT_HAND_POSE_ONNX, DEFAULT_PERSON_POSE_ONNX)

    config = Path(DEFAULT_CONFIG)
    return {
        "model_onnx": Path(DEFAULT_CLASSIFIER_ONNX),
        "prediction_config": (config if config.is_absolute()
                              else repo_root / config),
        "detector_onnx": Path(DEFAULT_DET_ONNX),
        "person_pose_onnx": Path(DEFAULT_PERSON_POSE_ONNX),
        "hand_pose_onnx": Path(DEFAULT_HAND_POSE_ONNX),
    }


def static_html_path() -> Path:
    """Find the UI both in the repository and a PyInstaller folder bundle."""
    candidates = [
        Path(__file__).with_name("static") / "video_segment_annotator.html",
    ]
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        candidates.extend([
            Path(bundle_root) / "static" / "video_segment_annotator.html",
            Path(bundle_root) / "data" / "gesture" / "annotation" / "static"
            / "video_segment_annotator.html",
        ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Cannot find static/video_segment_annotator.html in the application bundle")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    root, paths = find_video_paths(args.video)
    paths = include_video_directories(
        root, paths, args.include_video_directory)
    paths = exclude_video_stems_in_directories(
        root, paths, args.exclude_video_stems_in_directory)
    ensure_unique_stems(paths)
    videos = [probe_video(index, root, path)
              for index, path in enumerate(paths)]
    csv_path = args.output_csv.expanduser().resolve()
    project_path = (
        args.project_json.expanduser().resolve()
        if args.project_json else
        csv_path.with_name(csv_path.name + ".project.json"))
    static_path = static_html_path()
    prediction = None
    prediction_disabled = args.disable_model_prediction or args.annotation_only
    if not prediction_disabled:
        resolved_file = Path(__file__).resolve()
        repo_root = (resolved_file.parents[3]
                     if len(resolved_file.parents) > 3 else Path.cwd())
        defaults = prediction_default_paths(repo_root)
        model_onnx = args.model_onnx or defaults["model_onnx"]
        prediction_config = (args.prediction_config
                             or defaults["prediction_config"])
        detector_onnx = args.detector_onnx or defaults["detector_onnx"]
        person_pose_onnx = (args.person_pose_onnx
                            or defaults["person_pose_onnx"])
        hand_pose_onnx = args.hand_pose_onnx or defaults["hand_pose_onnx"]
        cache_dir = (args.prediction_cache_dir.expanduser().resolve()
                     if args.prediction_cache_dir else csv_path.with_name(
                         csv_path.name + ".prediction_cache"))
        default_model_name = (args.prediction_model_name
                              or model_onnx.expanduser().resolve().stem)
        variant_names = [model.name for model in args.prediction_model_variant]
        if default_model_name in variant_names or len(variant_names) != len(
                set(variant_names)):
            raise ValueError("Prediction model names must be unique")
        prediction = PredictionSettings(
            cache_dir=cache_dir,
            classifier_onnx=model_onnx.expanduser().resolve(),
            config_path=prediction_config.expanduser().resolve(),
            detector_onnx=detector_onnx.expanduser().resolve(),
            person_pose_onnx=person_pose_onnx.expanduser().resolve(),
            hand_pose_onnx=hand_pose_onnx.expanduser().resolve(),
            model_name=default_model_name,
            device=args.predict_device,
            model_variants=tuple(args.prediction_model_variant),
        )
    training = None
    if args.annotation_only and args.training_output_root is not None:
        raise ValueError("--annotation-only cannot be combined with batch training")
    if args.training_output_root is not None:
        if args.training_base_checkpoint is None:
            raise ValueError(
                "--training-base-checkpoint is required with training")
        training_output_root = args.training_output_root.expanduser().resolve()
        if training_output_root == Path("/tmp") or Path("/tmp") in (
                training_output_root, *training_output_root.parents):
            raise ValueError("Training output cannot be stored under /tmp")
        training = TrainingSettings(
            output_root=training_output_root,
            base_checkpoint=args.training_base_checkpoint.expanduser().resolve(),
            base_config=args.training_base_config.expanduser().resolve(),
            python_executable=args.training_python,
            device=args.training_device,
            gpu_device=args.training_gpu_device,
        )
    app = AnnotationApplication(videos, args.labels, csv_path, project_path,
                                static_path, prediction, training,
                                annotation_only=args.annotation_only)
    if prediction and not prediction.unavailable_paths():
        threading.Thread(
            target=warm_prediction_runtime,
            args=(prediction,),
            name="gesture-model-warmup",
            daemon=True,
        ).start()
    server = ThreadingHTTPServer((args.host, args.port),
                                 AnnotationRequestHandler)
    server.app = app  # type: ignore[attr-defined]
    actual_host, actual_port = server.server_address[:2]
    display_host = "127.0.0.1" if actual_host in {"0.0.0.0", "::"} else actual_host
    url = f"http://{display_host}:{actual_port}/"
    print(f"videos={len(videos)}")
    print(f"output_csv={csv_path}")
    print(f"project_json={project_path}")
    print(f"annotation_only={args.annotation_only}")
    if prediction:
        print(f"prediction_cache={prediction.cache_dir}")
        print(f"prediction_enabled={not prediction.unavailable_paths()}")
    if training:
        print(f"training_output_root={training.output_root}")
        print(f"training_enabled={not training.unavailable_paths()}")
    print(f"url={url}")
    print("Press Ctrl+C to stop.")
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping video annotator.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
