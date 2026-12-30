# FastFrameIQA 扩展检测器与离线搜索框架

版本：2026-12-30。原有 simple_iqa.py / FrameQuality API 与评分逻辑保持不变。新增 fastframe 包为独立的候选侦测与评估层；无需在线 AI 或模型权重。

## 1. 快速体验

```bash
python -m pip install -r requirements.txt
python -m fastframe picture.png
python -m fastframe --video clip.mp4 --freeze-after 30
python -m fastframe --bench 200
python -m unittest -v
```

单图默认不启用时间特征。视频以解码后的顺序逐帧输入；可变帧率视频的时间尺度应由调用方处理。连续场景切换、循环播放、seek 或新来源应 reset()。结果每行 JSON，保留原质量分，不因扩展告警自动扣分或丢帧。

```python
from fastframe import DetectorSuite
from fastframe.routing import route_findings

suite = DetectorSuite(temporal=True)
result = suite.check(frame)  # uint8 BGR、灰度或指定 RGB
# 仅选择本业务需要的检测器。已知存在网格的 UI 应转复核。
decision = route_findings(result["findings"], ["blockiness", "stripes"],
                          ambiguous=["blockiness"])
```

每个 finding 有 name、status、score 与 evidence。status 为 pass（低于不确定带）、fail（物理证据达到阈值）、unknown（特征缺失、阈值附近、规则禁用）。score 为各特征与阈值之比的最小值（1 为触发线），不是概率。业务层的 route_findings 返回 accept/flag/review，实际动作由调用方决定。可以对 review 接入小模型、VLM 或人工，但本项目未集成任何模型或远程服务。

## 2. 三个新增候选

| 检测器 | 最小特征与机制 | 已知限制 |
| --- | --- | --- |
| blockiness | 原始坐标横纵扫描线相位平均梯度，周期 8/16，在同一周期找两轴共有块边界超额强度 | 合法棋盘格、网格 UI、某些纹理会触发；不能检测所有花屏、彩色解码错误或随机坏块 |
| stripes | 同方向一致梯度的幅度 × 一致性 × FFT 周期能量占比，周期范围约 4–64 原图像素 | 合法栏杆、条纹艺术图等可能触发；不是单条线故障检测，也不检测任意形状条纹 |
| flicker | 64×64 采样点共同亮度变化的幅度 × 交替比例；8 个相邻帧间隔；对非共同变化清空历史 | 专用于较强的逐帧交替曝光；低频或非周期闪烁尚未覆盖；动态场景或切镜头可返回 unknown |

每方向最多 64 条原始扫描线，避免缩略图破坏块周期和细条纹。未知上下文的规则输出是证据层，几何图案与拍摄/传输异常不一定能凭单帧区分。

## 3. 可重复的离线搜索

```bash
# 生成每集合 24 个不同父场景的 train/dev/test 特征集
python -m fastframe.lab synth .local/lab --groups 24
python -m fastframe.lab calibrate \
  --train .local/lab/train.jsonl --dev .local/lab/dev.jsonl \
  --out .local/rules.json --report .local/calibration.json
# 冻结规则后才允许读取测试集
python -m fastframe.lab evaluate \
  --rules .local/rules.json --calibration .local/calibration.json \
  --test .local/lab/test.jsonl --report .local/test-report.json
```

训练集搜索离散阈值（训练特征分布的中点）；支持单特征或双特征逻辑与的结构搜索。每任务最多取 40 个训练集候选交给开发集排序。验收约束包括异常召回、正常误报与有效决策覆盖率，优先选择满足约束且项数少、留有安全间距的规则。未达门限的候选被禁用，运行时返回 unknown。实验默认 min_recall=.95、max_fpr=.01、min_coverage=.55；较低覆盖率门限是为了允许视频运动/切换时弃权，生产项目应按自身要求提高。

可用 --spec path.json 为每类标签指定不同的候选特征列表（JSON object name -> list of feature names）。当前没有无约束表达式进化、梯度训练、神经网络或 PySR 依赖。要扩展算子，先扩充 ArtifactFeatures 或通过自己的程序提供特征 JSONL。不要用测试文件生成阈值。

校准报告记录训练/开发文件 SHA-256、冻结规则 SHA-256、候选数量、各类计数及开发组 ID。evaluate 校验规则哈希及组隔离。它无法识别错误标注、重复内容改名的跨集泄漏或人在看测试结果后反复修改算法。每次重新调参要更换独立最终数据。

### 使用真实业务数据

准备三个互不重叠的 manifest JSONL，每行例如：

```json
{"id":"frame-001","group":"cameraA-session-001","split":"train","path":"images/frame1.png","labels":{"blockiness":false,"stripes":true}}
```

path 相对于 manifest 所在目录。labels 只有可信布尔标签；未标注的类型省略。对于有序视频帧，增加 sequence（同一条流标识）和连续的非负整数 frame_index。相邻帧、同原图的变换版本和同一个来源组不得跨 split。对视频预热帧可保留空 labels。extract 只读图片，不上传、执行或下载图片。

```bash
python -m fastframe.lab extract train-manifest.jsonl .local/train.jsonl
python -m fastframe.lab extract dev-manifest.jsonl .local/dev.jsonl
# 使用上方 calibrate。冻结完毕后再提取最终数据并 evaluate。
python -m fastframe.lab extract test-manifest.jsonl .local/test.jsonl
```

召回分母包含 unknown 阳性（未被检出），误报分母为所有阴性，同时报告 unknown 阴性和 coverage，避免把弃权当作成功。覆盖率与任务相关，应另行衡量时序事件级误报及延迟。

## 4. 原生 C++ / ARM NEON 算子

最新版本已提供完整 C++17 检测库和 Android JNI 接口，详见 [完整原生链路与真机验证](android-native.md)。以下为第一阶段扫描线核的实现和历史性能基线。

第一阶段仅将热点扫描线梯度和累积核移植成原生代码，保留 NumPy/OpenCV 作为默认可读参考实现。C ABI 为 ff_profiles，接收连续的 uint8 灰度扫描线矩阵，输出每个相邻像素差的绝对和、带符号和。ARM 编译时使用 NEON，其他架构使用标量回退；不依赖 OpenCV C++、第三方权重或 Android 权限。动态库来自你自己本地编译的可信源。

```bash
cmake -S native -B .local/native-build -DCMAKE_BUILD_TYPE=Release
cmake --build .local/native-build
ctest --test-dir .local/native-build --output-on-failure
# macOS 用 dylib；Linux 用 .so
python -m fastframe --bench 200 --native-library .local/native-build/libfastframe_profiles.dylib
```

Python 的 DetectorSuite(native_library=...) 也可显式指定路径。不传路径就使用 NumPy。原生测试包含随机灰度输入、窄图、向量尾部与 4K 长扫描线，并检查输出与标量参考完全一致。

Android 以 NDK 编译 arm64-v8a。以下命令需已安装 NDK 并设置 ANDROID_NDK_HOME 为其绝对路径。

```bash
cmake -S native -B .local/android-build \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release
cmake --build .local/android-build
```

输出 libfastframe_profiles.so 与 fastframe_profiles_selftest。使用 NDK 的静态 C++ 运行库避免独立 ADB 测试依赖未部署的 libc++_shared.so。CMake 目标已在 Android API 24 真机运行过。第一阶段尚未移植 FFT、图像采样、颜色转换、IQA 评分和 JNI；现已完成完整原生检测路径。离线规则搜索仍保留在 Python，尚未打包独立 APK。

## 5. 实测与边界

### 冻结合成测试集

规则由 24 个训练父场景及 24 个开发父场景搜索得到，冻结后对另 24 个种子场景测试。每个空间候选包含干净、模糊、噪声、普通 JPEG82、纯色、块伪影、条纹及复合失真；视频包含静止、缓慢曝光、快速曝光渐变、弱抖动、单次闪光、移动、强交替闪烁、切换。每个序列只使用预热后的最后一个时刻作为单个测试记录。完整数据、代码与哈希可复现，具体报告见 [validation](validation)。

| 检测器 | 搜索候选 | TP / 正例 | FP / 负例 | 未知阴性 | 覆盖率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| blockiness | 267 | 48/48 | 0/144 | 0 | 100% |
| stripes | 484 | 48/48 | 0/144 | 0 | 100% |
| flicker | 149 | 24/24 | 0/168 | 48 | 75% |

共 900 个候选，三个规则均被启用。冻结参数分别采用 block_excess、stripe_evidence 和 flicker_evidence 的单项阈值。三类均由同一合成生成机制派生，独立父场景组只有 24 个；没有业务统计意义上的 100% 准确率或零误报保证。未将该测试集反馈给新一轮搜索。

另用 Mac 上 14 张系统自带动物和花卉照片作外部压力探查。原图 14/14 未触发空间告警；原图施加强 8 像素块伪影和 18 像素周期强条纹后，各自 14/14 命中。样本不进仓库。这些照片不构成独立真实异常数据集。合法 8 像素棋盘格与正弦艺术条纹也分别触发告警，必须考虑输入内容与来源 profile。

### Mac mini M4 全检测链耗时

Python 3.11.14、NumPy 2.4.4、OpenCV 4.13.0、默认线程，交替输入两张预生成 BGR 图，预热 20 次、每分辨率 200 次；含原版 IQA、扩展空间和时间特征、规则决策，排除解码、采集与 JSON 输出。C++ 只替换扫描线累积核。

| 分辨率 | NumPy P50/P95 ms | NEON P50/P95 ms |
| --- | ---: | ---: |
| 320×180 | 0.661 / 0.671 | 0.634 / 0.641 |
| 1280×720 | 1.022 / 1.085 | 0.925 / 0.967 |
| 1920×1080 | 2.086 / 2.119 | 1.950 / 1.977 |
| 3840×2160 | 6.617 / 7.072 | 6.368 / 6.456 |

### Android 真机（ZUK Z2121）

ARM64、API 24，NDK 23.1.7779620，CMake Release 动态库 5,752 字节，使用静态 C++ 运行库。实际通过 ADB 在临时目录运行动态链接的自测，结束已清理两个测试文件。标量参考 27/27 通过。

| 核输入（64 条扫描线） | P50 μs | P95 μs |
| --- | ---: | ---: |
| 320 | 15.57 | 26.93 |
| 1280 | 54.53 | 54.58 |
| 1920 | 81.82 | 81.88 |
| 3840 | 195.94 | 195.99 |

预热 50 次、各 500 次，含扫描线核运算和输出累积清零；不包含图像解析、采样、FFT、Python 规则或应用开销。旧 Android linker 报告 PIE 标志警告，仍正确执行并以 0 退出。这是第一阶段扫描核耗时。完整 Android 整帧延迟已另行记录，见 [android-native.md](android-native.md)。

## 6. 下一轮

1. 以真实串流和实际摄像头画面建设按来源分组的标签集，含 UI 网格、解码器损坏、真实压缩伪影、光源变化。
2. 在保证召回/误报与覆盖率后再添加色块、错误宏块、局部行损坏、低频闪烁检测。
3. 将已验证的完整 C++/JNI 检测库接入真实应用采集链，测量持续负载、功耗、帧队列和端到端延迟。
4. 接入层按图像域选择检测器，unknown/含歧义告警才转给下一阶段复核。避免未经业务验证就丢帧。
