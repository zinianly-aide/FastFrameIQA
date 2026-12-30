# FastFrameIQA

用 CPU 快速检查截图、相机照片和视频帧。输入一帧就能返回 0–100 分、等级、中文原因、各分项以及原始指标。无需模型、GPU、联网或参考图。适合在 OCR、视觉模型或录制之前记录质量变化。

## 新增：完整原生检测器与研发框架

- [完整 C++17 / Android JNI 检测库](docs/android-native.md)：原质量评分、块/条纹/闪烁/冻结、FFT 与规则全部原生运行；ZUK Z2 真机 103/103 参考向量通过，1080p BGR P50 9.532 ms。
- [真实编码压力探查](docs/android-native.md#4-真实编码压力探查不是实际业务验收)：JPEG/H.264 实际编码、正常周期 UI 的误报边界、可选配准参考帧与独立复核。

- [扩展检测器、自动搜索与原生加速实测](docs/detector-framework.md)：三类候选检测器、统一 pass/fail/unknown、规则校准、评估报告、Mac 与 Android ARM64 原生核。
- 运行 `python -m fastframe photo.png` 检测原始质量及 8/16 像素块伪影、周期条纹；视频可检测逐帧交替曝光闪烁。
- 运行 `python -m fastframe.lab --help` 查看离线数据提取、阈值搜索及隔离测试。
- 原来的 `simple_iqa.py` 仍可独立使用。扩展告警不会自动丢帧或修改原质量评分。

## 方法论与研究来源

- [图像启发式检测器最佳实践](docs/methodology.md)：需求表达、最小算子词典、模型升级边界、Agent 搜索 SOP 与可复制提示词。
- [信息源、研究脉络与证据边界](docs/research-sources.md)：刘小排文章的线索、Weng/PySR/FunSearch 等原始研究、案例核对与 IQA 基础。

## 快速开始

建议 Python 3.11。已装 NumPy 和 OpenCV 的环境可以直接运行。服务器也可用 opencv-python-headless 代替 opencv-python，选择一种即可。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python demo.py --bench 500
python -m unittest -v
```

检测现有文件，每张图或每帧输出一行 JSON，视频帧序号从 0 开始。

```bash
python simple_iqa.py screenshot.png photo.jpg
python simple_iqa.py --video clip.mp4 --freeze-after 30 > frames.jsonl
```

## 接入实时画面

直接传原始帧，内部负责缩图，保留原始分辨率有助于发现噪声。每路流创建一个实例，切换来源或跳转时调用 `reset()`。尺寸或通道数变化会自动重置。实例有状态，请按帧顺序使用。

```python
import cv2
from simple_iqa import FrameQuality

quality = FrameQuality(freeze_after=30)
cap = cv2.VideoCapture("clip.mp4")
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = quality.check(frame)
        if result.score < 50 or result.suspected_freeze:
            print(result.score, result.grade, result.reasons, result.metrics)
finally:
    cap.release()
```

- 支持 uint8 灰度、BGR、BGRA，RGB 和 RGBA 用 `FrameQuality(order="RGB")`。忽略 alpha，透明图片需先按实际背景合成。宽和高均至少 8 像素。
- 默认 `freeze_after=None`，适合静止桌面、幻灯片和单图。动态流可按实际检测频率设置，例如每秒检测 10 次，设 30 约为 3 秒。首次采样为基准，第 31 帧持续相似才告警。静止内容与传输冻结仍需结合时间戳、解码状态判断。
- `metrics.frame_mad` 是缩略图相对于本段基准帧的逐通道平均绝对差最大值。默认容差 1.5，另检查局部峰值与 5×5 邻域，降低编码抖动影响。连续小变化会逐渐偏离基准，超限时更换基准。未启用或首帧时为 null。
- `result.to_dict()` 可直接序列化。等级下限依次为优 85、良 70、一般 50、差 30，低于 30 为不可用。建议先观察记录，按业务样本校准后再决定哪些帧跳过。

## 算法和边界

1. 默认按比例缩至长边 320 像素，统计灰度均值、标准差、有效灰度级、近黑白比例和通道均值跨度。近黑或近白像素达到 99.5% 且通道均值接近时判 0 分，近纯色判 5 分。
2. 在原图均匀采样最多 25 个 32×32 块。对 2×2 对角差分取绝对值中位数，按高斯噪声尺度换算，块足够多时取块估计值的下四分位，降低密集边缘对噪点的干扰。指标 `noise_sigma` 为亮度域估计值。
3. 对缩略图的四邻域拉普拉斯方差做噪声修正，再用原始块内部的拉普拉斯均方根限制清晰度，避免缩图掩盖失焦。裁掉拼块边界，减少假边缘。
4. 各分项映射到 0–1。清晰度、亮度、对比度、纯净度、层次的权重依次为 3、1.5、2、3、1。每项加 0.03 并除以 1.03 后求加权几何平均，乘以 100。疑似冻结时最高 20 分。

这是启发式质量分。大面积纯色 UI、黑底字幕、线稿、暗景可能被低估，细密重复纹理可能影响噪点估计，局部缺陷可能落在采样区外。分数不评价内容语义、构图或可读性。核心 simple_iqa.py 未专门检测块状压缩伪影和花屏；扩展层提供周期块边界/条纹候选，但不覆盖任意花屏或压缩损伤。调整 `max_side` 或输入来源后应重新检查阈值。

## 验证记录

Apple M4，arm64，Python 3.11.14，NumPy 2.4.4，OpenCV 4.13.0，GCD 默认配置，OpenCV 报告 10 线程。运行 `python demo.py --bench 500`，每组预热 20 次后交替输入两张预生成的 BGR 画面，开启重复帧检查。计时包含缩放、原图采样、打分和帧间判断，排除解码、采集、JSON 输出与网络。结果随设备和负载变化。

| 输入 | P50 毫秒 | P95 毫秒 |
| --- | ---: | ---: |
| 320×180 | 0.291 | 0.374 |
| 1280×720 | 0.321 | 0.328 |
| 1920×1080 | 1.208 | 1.244 |
| 3840×2160 | 4.373 | 4.440 |

`python demo.py` 的 720p 合成样本，清晰 100，模糊 36.4，高斯噪声 36.4，过暗 42.1，低对比度 34.5，黑屏和白屏 0，纯色 5。可用 `--json` 查看各项指标。

另用本机 14 张 512×512 动物和花卉照片作开发校准，原图 81.8–100 分。对每张图分别施加高斯模糊（σ=5 像素）和独立通道高斯噪声（σ=30，8 位），两组各 14 张均触发对应原因，均低于 37 分。原图中一张提示缺乏细节、一张提示亮度和对比度偏低。样本参与了调参，不能据此推算实际业务准确率。仓库不包含这些照片。
