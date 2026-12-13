#!/usr/bin/env python3
"""Desktop entry point for the model-free gesture video annotator."""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path
from typing import Sequence

try:
    # Works when this small tool is copied without the rest of the repository.
    from video_segment_annotator import main as annotator_main
except ImportError:
    from data.gesture.annotation.video_segment_annotator import (
        main as annotator_main,
    )


def choose_video_folder() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise RuntimeError(
            "当前 Python 未安装 Tk 图形界面组件，请传入视频文件夹路径启动。"
        ) from exc

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askdirectory(
        parent=root,
        title="选择待标注视频文件夹",
        mustexist=True,
    )
    root.destroy()
    return Path(selected).resolve() if selected else None


def show_error(message: str) -> None:
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        messagebox.showerror("Gesture 离线视频标注", message, parent=root)
        root.destroy()
    except Exception:
        print(message, file=sys.stderr)


def available_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="选择视频文件夹并启动不带模型的离线标注工具。")
    parser.add_argument(
        "video_folder",
        nargs="?",
        type=Path,
        help="可选；省略时弹出文件夹选择窗口。",
    )
    parser.add_argument(
        "--output-name",
        default="annotations.csv",
        help="标注文件名，保存在所选视频目录内（默认 annotations.csv）。",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="本地端口；0 表示自动选择空闲端口。",
    )
    return parser.parse_args(argv)


def run(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    folder = (args.video_folder.expanduser().resolve()
              if args.video_folder else choose_video_folder())
    if folder is None:
        return 0
    if not folder.is_dir():
        raise FileNotFoundError(f"视频文件夹不存在：{folder}")
    if Path(args.output_name).name != args.output_name:
        raise ValueError("--output-name 只能是文件名，不能包含目录。")
    if not args.output_name.lower().endswith(".csv"):
        raise ValueError("--output-name 必须以 .csv 结尾。")
    if not os.access(folder, os.W_OK):
        raise PermissionError(f"没有写入视频文件夹的权限：{folder}")

    output_csv = folder / args.output_name
    port = args.port or available_port()
    print("Gesture 离线视频标注工具")
    print(f"video_folder={folder}")
    print(f"output_csv={output_csv}")
    print("prediction=disabled")
    print("关闭本窗口或按 Ctrl+C 可停止服务。")
    annotator_main([
        "--video", str(folder),
        "--output-csv", str(output_csv),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--annotation-only",
        "--open-browser",
    ])
    return 0


def main() -> None:
    try:
        raise SystemExit(run())
    except KeyboardInterrupt:
        raise SystemExit(0)
    except Exception as exc:
        show_error(f"启动失败：{exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
