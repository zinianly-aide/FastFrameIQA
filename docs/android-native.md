# 完整原生检测器（C++17 / Android JNI）

2026-12-30。将原版质量评分、原图采样、颜色转换、冻结检测、扫描线、FFT 周期分析、闪烁状态机及规则决策全部移入 C++。Python 实现仍是可读参考，训练/搜索仍在开发机离线完成；运行设备不需要 Python、OpenCV、模型权重、GPU、网络或特殊权限。

## 1. 编译与调用

macOS / Linux：

```bash
cmake -S native -B .local/native-build -DCMAKE_BUILD_TYPE=Release
cmake --build .local/native-build
ctest --test-dir .local/native-build --output-on-failure
python -m unittest -q
python -m tools.validate_native --library .local/native-build/libfastframe_detector.dylib
```

Linux 将 dylib 替换为 .so。Python 原生对照单元测试会使用本机 C++ 编译器自动构建临时库；没有编译器时相关测试会跳过。C ABI 见 [detector.h](../native/detector.h)，旧扫描线库继续支持独立调用。

```python
from fastframe.native_detector import NativeDetector

with NativeDetector(".local/native-build/libfastframe_detector.dylib",
                    temporal=True, freeze_after=30) as detector:
    # 可选：安装离线冻结规则
    # detector.load_rules(".local/rules.json")
    result = detector.check(frame)  # uint8 灰度/BGR/BGRA，RGB 需指定 order
    print(result["quality"]["score"], result["statuses"], result["features"])
```

输出保留原质量评分、原因、完整 37 项原始指标对应的字段和三种空间/时序状态。与原 Python DetectorSuite 的外层返回结构不同：原生 wrapper 提供 statuses 字典，参考实现提供 findings 列表。不能直接互换两个外层接口。NaN 在 Python 转成 None；C/Java 应按未知指标处理。每路有序流单独创建一个上下文，切换来源、跳转或画面格式时 reset，结束释放。静态截图不开冻结/闪烁。输入 alpha 被忽略；预先合成透明层。

Android arm64-v8a，API 24 起（已在 API 24 测试）：

```bash
cmake -S native -B .local/android-build \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 \
  -DANDROID_STL=c++_static -DCMAKE_BUILD_TYPE=Release
cmake --build .local/android-build --target fastframe_detector
```

把 [Java wrapper](../android/src/main/java/io/fastframe/iqa/NativeDetector.java) 放入应用 Java 源集，把 libfastframe_detector.so 放到应用 src/main/jniLibs/arm64-v8a/ 下，或从 Gradle externalNativeBuild 指向 native/CMakeLists.txt 且仅构建 fastframe_detector 目标。无需两种方式同时使用。现阶段只提供库和源文件，未打包独立 APK/AAR，也未修改 QuestPhoneStream。

```java
import io.fastframe.iqa.NativeDetector;

// directBuffer 是实际采集层提供的 direct ByteBuffer，position/limit 已设定。
// YUV_420_888 的 Y 平面可直接按行 stride 输入灰度（要求 pixelStride == 1）。
try (NativeDetector detector = new NativeDetector(true, 30)) {
    NativeDetector.Result result = detector.analyze(directBuffer,
        width, height, rowStride, NativeDetector.GRAY);
    double quality = result.score();
    int block = result.blockiness(); // 0 pass, 1 fail, 2 unknown
    int reasons = result.reasons(); // bitmask，可与 BLUR、NOISE 等常量按位判断
}
```

在实时循环中重复使用 detector，而不是每帧重新创建。RGB/RGBA 或 BGR/BGRA 要选择对应 format；不接受 NV12/NV21 整块缓冲区，也不支持任意像素步长。支持行填充，输入必须完整并在调用期间不被修改。采集、颜色选择、线程调度、解码和屏幕权限仍由应用负责。只传 Y 平面时不检测色彩异常。

## 2. 冻结规则与可信参考

离线搜索建立的三类规则可以部署到原生端。Python load_rules() 读取 JSON；C ff_set_rule / Java setRule 接收 detector index（0 blockiness、1 stripes、2 flicker）、1～2 个支持的 artifact metric index、正阈值、margin 和 enabled。margin 为 0～小于 1；禁用规则返回 unknown。不支持任意新算子、任意表达式或新任务名；新增特征仍需移植、测试并重新冻结。默认阈值与 Python 默认检测器一致，不会自动使用实验搜索结果。

合法网格 UI 和正常周期条纹可与失真产生相同像素证据。对于调用者明确知道内容应保持一致、且已经配准的固定界面，新增完整像素参考比较：平均绝对误差 MAE、最大差、至少一通道差值达到 16 的像素比例、最差 32×32 局部 tile 的 MAE。没有可靠参考就不使用这条路径；不将上一帧默认当成正确参考。参考尺寸与通道须相同，alpha 被忽略。

```python
from fastframe.reference import route_known_reference

comparison = detector.compare_reference(frame, known_good_reference)
findings = [{"name": k, "status": v}
            for k, v in result["statuses"].items()]
decision = route_known_reference(findings, ["blockiness", "stripes"],
                                 comparison)
```

此例需在上述 detector 尚未关闭时运行。默认要求参考完全一致；匹配只能解释原有 blockiness/stripes 告警，不覆盖原始质量分或时序结果。不匹配至少送 review（已有 flag 不降级），并不自动判故障。压缩流正常就可能与参考不完全一致，只有指定来源的独立标注测试验证过，才允许收宽容差。Java compareReference 返回同样四个指标，由应用实现自己的路由，不内置自动忽略告警。

## 3. 验证

- Mac mini M4：140 次跨后端对照（126 次合成/时序输入、14 张系统照片），最大评分差 0.1；等级、质量原因、三项异常状态、重复帧状态均零不一致。见 [native-parity.json](validation/native-parity.json)。这是实现一致性验证，不是业务准确率证明。
- ZUK Z2（Z2121、ARM64、Android API 24）：NDK 23.1.7779620，Release + strip 的完整动态库 269,464 字节（约 263 KiB，含 JNI 和 C++ runtime）。103/103 个合成 Python 参考向量通过，最大分差 0.100；另通过短缓冲拒绝、参考帧和自定义规则检查。透过 adb/app_process 在临时目录实际执行 Java/JNI，测试完成清除文件，未安装 APK、未使用 root。
- Python 独立测试 32 项通过，含参考帧路由、跨后端校验、规则、带填充输入等。

复现真机测试：先生成合成参考向量，不把本机照片传到手机。

```bash
python -m tools.validate_native --vectors .local/android-vectors.bin
mkdir -p .local/java-classes .local/dex
javac --release 8 -d .local/java-classes \
  android/src/main/java/io/fastframe/iqa/NativeDetector.java \
  android/src/test/java/io/fastframe/iqa/NativeSelfTest.java
jar cf .local/fastframe-test.jar -C .local/java-classes .
"$ANDROID_HOME/build-tools/36.1.0/d8" --min-api 24 \
  --output .local/dex .local/fastframe-test.jar
jar cf .local/fastframe-test-dex.jar -C .local/dex classes.dex
```

真机运行使用 adb push 将 DEX jar、synthetic vectors 与 libfastframe_detector.so 放入你选定的设备临时目录，然后通过 CLASSPATH=<DEX jar> app_process /system/bin io.fastframe.iqa.NativeSelfTest <绝对库路径> <向量路径> 调用。请指定正确 adb 设备、确认测试目录独立，并在测试后清理仅本次生成的文件。

### 整帧性能

单路调用，预热后交替输入预生成画面，开启时间特征。包含颜色转换、图像采样、IQA、冻结检查、FFT 与规则，Mac 经 Python ctypes 包装，ZUK 经 Java/JNI。排除采集、解码、日志、网络、应用自身开销。表中 P50/P95 单位 ms，不能视为整条串流的 fps。

| 分辨率 | Mac M4 灰度 | Mac M4 BGR | ZUK Z2 灰度 | ZUK Z2 BGR |
| --- | ---: | ---: | ---: | ---: |
| 320×180 | 0.331/0.335 | 0.395/0.402 | 1.820/1.907 | 2.409/2.622 |
| 1280×720 | 0.623/0.629 | 0.730/0.740 | 5.194/5.452 | 7.808/8.021 |
| 1920×1080 | 0.937/0.943 | 1.125/1.135 | 7.208/7.316 | 9.532/9.722 |
| 3840×2160 | 2.316/2.340 | 3.341/3.498 | 15.358/15.763 | 24.396/24.587 |

Mac 每组 100 次、预热 15 次；ZUK 每组 120 次（4K 60 次）。Mac 上一版混合实现 1080p BGR P50 为 1.950 ms。新版本减少约 42% 中位耗时。设备温度、输入纹理、stride、帧间行为及系统负载都会影响结果。参考比较为可选额外步骤，不计入此表。

## 4. 真实编码压力探查（不是实际业务验收）

3 张原创测试 UI、5 张系统照片，共 8 个来源；每个来源原图及实际 JPEG、H.264/libx264 编解码后的 6 种变体，56 条记录。原始 UI 中包含正常棋盘格和条纹，用以证实误报边界。H.264 是单帧编码探查，非实际跨帧丢包或花屏。照片不提交，匿名指标见 [codec-probe.json](validation/codec-probe.json)。

| 编码介入 | 块状告警 / 8 | 条纹告警 / 8 | 参考不匹配或复核 / 8 | 平均 MAE |
| --- | ---: | ---: | ---: | ---: |
| 原图 | 1 | 1 | 0 | 0.000 |
| JPEG 90 | 1 | 1 | 7 | 1.080 |
| JPEG 30 | 5 | 1 | 8 | 3.263 |
| JPEG 5 | 6 | 1 | 8 | 8.397 |
| H.264 QP18 | 1 | 1 | 8 | 0.677 |
| H.264 QP32 | 1 | 1 | 8 | 2.201 |
| H.264 QP48 | 2 | 1 | 8 | 8.948 |

```bash
python -m tools.codec_probe --out .local/codec-probe.json
# 可选 --photos /path/to/local/pngs；--jpeg-only 不需要 ffmpeg/libx264
```

高 QP 的图像可发生明显变化，但周期块告警仍不一定触发；H.264 QP48 只出现 2 次 raw 块告警（含 1 次合法网格基线）。不能据此声称检测所有编码伪影。编码参数不是人工业务标签；参考不一致也不等于不可接受。下一阶段需要采集独立的实际 QuestPhoneStream/摄像头数据，按来源分组、盲标、冻结测试，再决定是否添加局部坏块、色彩错误、帧丢失指标或训练模型。在此之前仅建议观测与复核，不默认自动丢帧。
