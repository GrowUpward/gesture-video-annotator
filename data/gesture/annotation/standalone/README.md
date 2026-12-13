# Gesture 离线视频标注工具

这是不包含模型预测、CUDA、训练代码和 Docker 的纯标注版本。它复用正式标注页面，支持逐帧查看、IN/OUT、区间拖动、撤销/恢复、上一/下一片段和抽样 HTML 导出。

## 其他人如何使用

1. 获取与自己操作系统一致的 `GestureVideoAnnotator` 文件夹。Windows、macOS、Linux 需要分别在对应系统打包，不能跨系统通用。
2. 双击其中的 `GestureVideoAnnotator`（Windows 为 `GestureVideoAnnotator.exe`）。不要只复制 exe；整个文件夹需要一起保留。
3. 在弹出的窗口中选择待标注视频文件夹，浏览器会自动打开。
4. 标注结果自动保存为所选目录中的 `annotations.csv`，完整编辑状态保存为 `annotations.csv.project.json`。再次选择同一目录会自动续标。
5. 关闭启动程序的终端窗口即可停止本地服务。服务仅监听 `127.0.0.1`，不会暴露给局域网。

CSV 每行格式为：

```text
视频名,起始帧,结尾帧,手势类别
```

视频名不含扩展名，帧号从 1 开始，起止帧都包含在区间内。

## 从源码直接运行

安装 `opencv-python-headless` 和 `imageio-ffmpeg` 后，在仓库根目录执行：

```bash
python data/gesture/annotation/standalone_launcher.py
```

也可以跳过文件夹选择窗口：

```bash
python data/gesture/annotation/standalone_launcher.py /path/to/videos \
  --output-name annotations.csv
```

## 生成便携包

在目标操作系统上执行：

- macOS/Linux：`bash data/gesture/annotation/standalone/build.sh`
- Windows PowerShell：`data\gesture\annotation\standalone\build.ps1`

输出位于本目录的 `dist/GestureVideoAnnotator/`。打包使用文件夹模式，不使用运行时解压到 `/tmp` 的单文件模式；构建环境、工作目录和产物路径会在构建开始前打印。

构建目录通常少于 700 MiB，最终分发文件夹通常远小于带模型的 Docker 镜像。视频不会被复制到工具包，也不会创建预测缓存。

## 视频兼容性

H.264 MP4 会直接播放。其它编码会通过便携包自带的 FFmpeg 在内存中转码，原视频不会被改写。大视频首次开始播放时，兼容转码可能需要等待；逐帧预览仍由 OpenCV 直接读取。
