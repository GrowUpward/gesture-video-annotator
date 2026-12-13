# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files


standalone_dir = Path(SPECPATH).resolve()
annotation_dir = standalone_dir.parent
repo_root = annotation_dir.parents[2]

datas = [
    (str(annotation_dir / "static" / "video_segment_annotator.html"), "static"),
]
datas += collect_data_files("imageio_ffmpeg")

analysis = Analysis(
    [str(annotation_dir / "standalone_launcher.py")],
    pathex=[str(annotation_dir), str(repo_root)],
    binaries=[],
    datas=datas,
    hiddenimports=["cv2", "imageio_ffmpeg"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "onnxruntime",
        "torch",
        "mmengine",
        "mmpose",
        "mmdet",
    ],
    noarchive=False,
)

pyz = PYZ(analysis.pure)

executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="GestureVideoAnnotator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

bundle = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="GestureVideoAnnotator",
)
