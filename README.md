# Gesture Video Annotator

![视频标注工具界面](docs/annotator-screenshot.png)

离线视频区间标注工具。选择本地视频文件夹后，在浏览器中逐帧标注手势区间；结果保存为所选目录下的 `annotations.csv`，编辑状态保存为 `annotations.csv.project.json`。支持 IN/OUT 快捷键、区间拖拽、撤销恢复、视频切换和 CSV 导出。

## 源码运行

需要 Python 3.10+，并安装 `opencv-python-headless` 和 `imageio-ffmpeg`。在仓库根目录运行：

```bash
python data/gesture/annotation/standalone_launcher.py
```

或指定视频目录：

```bash
python data/gesture/annotation/standalone_launcher.py /path/to/videos
```

## 打包

macOS/Linux：

```bash
bash data/gesture/annotation/standalone/build.sh
```

Windows PowerShell：

```powershell
data\gesture\annotation\standalone\build.ps1
```

将完整的 `data/gesture/annotation/standalone/dist/GestureVideoAnnotator/` 文件夹交给同事。不同操作系统需要分别打包。详见[离线版说明](data/gesture/annotation/standalone/README.md)。

仓库不包含视频数据、模型权重和预测缓存。启动器使用纯标注模式，不需要 Docker、CUDA 或模型文件。
