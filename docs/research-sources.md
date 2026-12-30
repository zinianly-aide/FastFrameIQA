# 信息源、研究脉络与证据边界

检索日期：2026-12-30。本文是 FastFrameIQA 的独立研究笔记，链接供核查。区分作者实验自报、独立复测、学术论文、社交传播与本项目验证。所列外部研究尚未在本仓库独立复现。

## 1. 传播链与研究链

用户提供的灵感来源是刘小排的微信公众号文章《在AI眼里，人类的代码写得实在是太烂》（用户提供日期 2026-12-30）。已通过 [刘小排 GitHub 主页](https://github.com/liuxiaopai-ai) 找到其公开账号 [@bourneliu66](https://x.com/bourneliu66)。截至本次检索，未找到可访问、可核对全文的该篇原始微信链接。故标题、日期与案例列表依用户提供信息记录，暂不能确认他实际引用了哪些链接或上下游作者有无直接交流。若取得原文，将补充确切 URL 与引用关系。

```mermaid
flowchart TD
  A["传统计算机视觉与统计学习"] --> D["启发式视觉检测"]
  B["PySR（2023）"] --> M["Cranmer 字节级 MNIST（2026-12）"]
  C["FunSearch（2023）"] -. 相关方法 .-> H["Agent 程序搜索"]
  W["Weng Learning Beyond Gradients（2026-05）"] --> X["Weng Beating Neural Nets with Code（2026-12）"]
  X --> S["LotusDecoder 语音命令"]
  M --> S
  H -. 方法关联 .-> D
  X -. 用户转述中的案例 .-> L["刘小排文章（原文链接待补）"]
  M -. 用户转述中的案例 .-> L
  L --> F["FastFrameIQA 研发灵感"]
  D --> F
```

实线表示可观察的方法继承或公开声明的启发，虚线代表方法上的关联或用户转述中的内容，不建立未经证实的直接引用关系。

## 2. 上游原始资料

| 时间 | 来源与证据 | 对本项目的启发 |
| --- | --- | --- |
| 2023-05 | Miles Cranmer，[Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl](https://arxiv.org/abs/2305.01582)，论文预印本 | 在表达式空间搜索公式，兼顾误差与复杂度；适合低维特征与少量常数 |
| 2023-12 | Romera-Paredes 等，[FunSearch](https://www.nature.com/articles/s41586-023-06924-6)，Nature 研究论文 | 把代码生成与独立评估器结合；评价函数应可执行 |
| 2026-05-07 | Jiayi Weng，[Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/)，作者博客与[实验仓库](https://github.com/Trinkle23897/learning-beyond-gradients) | 用编码 Agent 迭代程序策略，记录失败、回归测试与历史；复杂性会影响长期维护 |
| 2026-12-24（后续更新） | Jiayi Weng，[Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)，作者博客与[复现资料](https://github.com/Trinkle23897/beating-neural-nets/blob/main/REPRODUCE.md) | 用独立开发数据对多个候选策略择优；冻结后比较测试成绩 |
| 2026-12-27 | Miles Cranmer，[154B MNIST 社交帖](https://x.com/MilesCranmer/status/2137236204248764563)，原帖直连本次检索不可打开，见下方复测报道 | 低维频域特征与压缩系数可构成非常小的分类器 |
| 2026-12-28 | JP Caparas，[An MNIST digit reader that fits in 154 bytes](https://news.sulat.com/2026/12/28/smallest-mnist-classifier/)，第三方实测 | 除复核公开准确率，还做位移、噪声等反例测试 |
| 2026-12-28 | LotusDecoder，[语音命令 562B 实验](https://x.com/LotusDecoder/status/2137430681869492327)，[公开镜像](https://nitter.gq/LotusDecoder/status/2137430681869492327) | 作者明确提及 Weng、Cranmer 等工作；社交帖是自报，训练与评测需进一步核实 |

PySR 属于符号回归工具。FunSearch 属于带评估器的程序搜索方法。Weng 所述 Heuristic Learning (HL) 是更宽泛的研发过程，允许直接编辑算法、数据结构、状态或规则，并可能使用经典机器学习拟合系数。三者有关联，但不能等同，也不能推断都由同一个研究团队发明。

## 3. 如何解读流传案例

| 案例 | 核对结果 | 必须保留的限制 |
| --- | --- | --- |
| MNIST 154 字节、约 95% | Cranmer 自报，Caparas 在 MNIST 10,000 张测试图报告 95.11% | 权重压缩进源码；需要 NumPy。第三方位移 3 像素测试平均约 60%，无法推断任意手写图的准确率 |
| 88 字节版本 | 本次没有核实该精确字节数及统一评测协议 | 不列作已证实记录；不同语言、库、字符编码和计数口径的极限压缩不可直接比较 |
| 20 语种、487 字节、58 微秒 | 用户转述；未检索到足够可靠的原始代码和测速来源 | 暂不确认 |
| 语音指令 562 字节 | LotusDecoder 社交帖报告 12 类、约 0.15 ms 单核 | 含权重，未独立核验训练、测试划分和准确率；与开放语音识别不同 |
| ImageNet 237 行、66.0% Top-1 | Weng 报告多尺度 Fisher 特征及岭回归，并提供复现资料 | 约 62.18 MiB 学习所得权重；同文 ResNet-18 为 69.8%/44.66 MiB。H200 P95 20.77 ms，对比 AlexNet 17.38 ms；无法由行数推断体积或速度优势 |
| 19 路围棋约 2,000 行 C++ | Weng 自报对 Pachi 500 384/512 胜；直接让模型下棋为 6/32 | 使用自对弈、树和表等约 34.9 MiB 数据；75% 是指定对手的结果 |
| 转笔 365 字节 89.2% | Weng 12/28 更新中的模拟器实验 | 动作序列仍包含参数，比较任务和 Unitree 训练目标不同；不能推出真实机器人泛化 |

上表属于资料核查，未在本项目复现外部实验。ImageNet 结果尤其表明，没有神经网络或反向传播不等于没有训练、没有权重、没有大量数据。同一作者报告的其他视觉任务中，Fisher + 岭回归在街景分割（CamVid）及单目深度（NYU Depth V2）落后各自 CNN 基线。可据此支持针对实际目标分级比较的工程策略，不能据此证明任何任务永远必须/不必使用神经网络。

## 4. 图像检测的直接研究基础

| 来源 | 关注问题 | 如何使用 |
| --- | --- | --- |
| Wang 等，2004，[Structural Similarity (SSIM)](https://www.ece.uwaterloo.ca/~z70wang/research/ssim/) | 全参考图像质量比较 | 有参考帧或模板时评估结构一致性，先做必要的配准 |
| Mittal、Moorthy、Bovik，2012，[BRISQUE](https://pubmed.ncbi.nlm.nih.gov/22910118/) | 基于自然图像统计的无参考 IQA | 作为经典学习算法基线；自然统计与 UI 场景有域差异 |
| Bergmann 等，2019，[MVTec AD](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf) | 工业缺陷/异常分类与定位的数据集 | 有正常工件样本时，比较配准/统计检测与学习特征，并考虑数据许可 |
| Hosu 等，2019，[KonIQ-10k](https://arxiv.org/abs/1910.06180) | 真实自然图像的人评质量与盲 IQA | 如果需求转向主观画质，使用人评质量而非本项目规则生成的标签来评估 |

我们当前在 FastFrameIQA 做的是可枚举失真的低成本启发式侦测，属于工程原型；没有声称发明上述经典视觉算子，也没有复制外部项目代码/权重。

## 5. 优先阅读路线

1. 若希望设计 Agent 自迭代流程，先读 Weng 五月文章，再读十二月的复现记录，重点看评估器、候选选择和隔离测试。
2. 若希望压缩计算，读 PySR 方法与 MNIST 第三方压力测试，重点看表达式、系数和输入分布。
3. 若要拓宽检测器覆盖范围，先根据有无参考图选择 SSIM、无参考统计或工业异常数据集进行比较。
4. 若关心开放语义或泛化，建立真实部署盲测，使用小模型与经典基线进行公平对比。
