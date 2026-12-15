# 驾驶员疲劳驾驶检测系统

基于双模型（YOLO11m ONNX）的实时疲劳驾驶检测系统。重构版引入**分层 ROI 推理**、**双模态协同注意力（INNO-1）**、**个性化驾驶基线（INNO-2）**、GPU 自适应/回退、物理 IO 反馈等新特性。

> **模型**：Model A `models/Model_A/yolo11m_fatigue_fp16.onnx`（5 类疲劳，输入 960）、
> Model B `models/Model_B/yolo11m_behavior_fp16_640.onnx`（phone/cigarette，输入 640，无 P2 头），
> 二者均 FP16、各约 20.1M 参数。
> **2026-10-07 已换装 2026-10 新训练版**（10-16 同 val 新旧同台验证：A 与旧版持平略优、B 全面胜出）。

## 目录

- [项目简介](#项目简介)
- [重构思路与原版差异](#重构思路与原版差异)
- [目录结构](#目录结构)
- [环境搭建](#环境搭建)
- [启动方法](#启动方法)
- [测试方法](#测试方法)
- [配置说明](#配置说明)
- [已知限制](#已知限制)

---

## 项目简介

本系统通过摄像头实时捕获驾驶员面部视频，经过以下流程判断疲劳/分神状态：

```
摄像头/视频帧 → 场景自适应预处理 → 模糊拒帧（Laplacian 方差）→ Model A（疲劳检测: face/eye_closed/mouth_open/eye_open/person）
    → 分层 ROI → Model B（行为检测: phone/cigarette）
    → INNO-3 几何验证（手机/香烟是否真的在使用）
    → 时序推理引擎（PERCLOS + 眨眼率 + 行为持续时间 + 四级状态机）
    → 协同注意力增强 + 个性化基线融合
    → 分级报警（音频 + LED 物理反馈）
```

### 创新点

| 编号 | 名称 | 说明 |
|------|------|------|
| **INNO-1** | 双模态协同注意力 | 5×5 注意力矩阵 + 5 条规则，跨模态修正检测阈值：手机使用降低闭眼敏感度、闭眼持续提升手机搜索灵敏度、手机+闭眼报警升级、香烟+张嘴加速判定、低质量人脸全局保护 |
| **INNO-2** | 个性化驾驶基线 | 纯 NumPy 统计人脸基线（PCA + 留出集尺度校准，零 torch 依赖）学习驾驶员正常状态，异常分+PERCLOS 多模态融合，EMA 自适应更新基线统计量 |
| **INNO-3** | 几何感知的空间分神判定 | 用检测框几何关系（人脸 IoU/中心距离/手部活跃区/跨帧运动）验证手机香烟是否真的在使用：贴近面/手持=确认使用，远处静止=忽略；与 INNO-1 联动（几何未验证不参与跨模态规则） |
| **多人防误检** | 主驾驶员锁定 | 三层过滤（person→face→眼口），副驾检测不污染疲劳判定 |
| **模糊拒帧** | 动作模糊应对 | Laplacian 方差检测模糊帧：跳过推理、时序不写入（闭眼段/行为计时不中断）、画面 hold-over、超限强制采样防"失明" |
| **摄像头热插拔** | 自动扫描接入 | 启动时无摄像头也能照常打开软件：后台按间隔扫描，插入后自动接入（拔掉自动转无源、插回自动恢复），无需重启或手动点「切换摄像头」 |

---

## 重构思路与原版差异

| 维度 | 原版 | 重构版 |
|------|-----------|----------------|
| 架构 | 单文件紧耦合 (`detect.py` ~2000行) | 分层模块化 (`src/` 包，每模块单一职责) |
| 推理模式 | 全图串行推理 | **分层 ROI 推理默认开启**：Model A 全图→face ROI→Model B 仅在 ROI |
| 模型加载 | 写死 GPU/CUDA | GPU→CPU 自动回退 + OOM 动态切换 |
| 输入尺寸 | Model B 写死 640 | 从 ONNX 模型动态读取（Model A=960 / Model B=640），勿回退写死 |
| 跨平台 | Windows 硬编码（`msvcrt`, `QMediaPlayer`） | `platform_utils.py` 抽象，Windows/macOS/Linux 适配 |
| 行为计数 | 基于帧数 | **基于时间戳**（`behavior_duration_sec`），不受帧率影响 |
| 时序引擎 | 四态状态机单模块 | 独立 `TemporalReasoningEngine`，降级延迟 2s 防抖 |
| 预处理 | 所有亮度均 CLAHE | bright/normal 场景返回原帧，**训练-推理一致性** |
| 物理反馈 | 无 | USB 继电器+LED（CH340），按报警等级驱动 |
| 多人检测 | NMS 中 person 仅保留最高置信度 | **三层主驾驶员锁定**（person→face→眼口），副驾检测不污染疲劳判定 |
| 基线 | 无 | INNO-2 个性化基线（纯 NumPy 统计基线 PCA，零 torch 依赖） |

---

## 目录结构

```
疲劳驾驶检测系统/
├── run.py                 # 统一入口
├── config.yaml            # 全局配置
├── README.md              # 本文件
├── src/
│   ├── config.py          # 配置加载与校验
│   ├── preprocess.py      # 场景自适应预处理（4级亮度+CLAHE）
│   ├── detector.py        # 双模型 ONNX 检测器（分层 ROI+NMS+OOM 回退+多人防误检）
│   ├── temporal_engine.py # 时序推理引擎（PERCLOS+眨眼率+状态机）
│   ├── cross_modal_attention.py  # INNO-1 协同注意力
│   ├── baseline.py        # INNO-2 个性化基线（纯 NumPy 统计基线+融合器）
│   ├── geometry_verifier.py  # INNO-3 几何感知分神判定（W2 新增）
│   ├── alarm.py           # 分级报警引擎（pygame 音频+冷却）
│   ├── fps_meter.py       # FPS 统计（滑动窗口平均）
│   ├── pipeline.py        # 检测管线（编排所有模块）
│   ├── physical_io.py     # 物理 IO 控制（USB 继电器+LED）
│   ├── platform_utils.py  # 跨平台工具
│   ├── logging_setup.py   # 日志配置
│   └── gui.py             # GUI（PySide6，单文件）
├── tests/                 # 单元测试（pytest）
├── scripts/               # 工具脚本
│   ├── setup_env.ps1      # Windows 一键环境配置（CUDA 12 稳定线）
│   ├── setup_env.sh       # Linux 一键环境配置（CUDA 12 稳定线）
│   ├── smoke_test.py      # 冒烟测试（mock 重依赖，无 GPU/模型亦可跑）
│   ├── diag_anchor.py     # 主驾驶锁定诊断（核对/调 driver_side，彩排前必跑）
│   ├── train.py           # 训练脚本（YOLO11m，Model A/B + ONNX 导出）
│   ├── generate_sounds.py            # 报警音频再生成（响度递进 55/75/100%）
│   ├── generate_voice_sounds.ps1     # 中文语音版报警音频（系统 TTS）
│   └── normalize_voice.py            # 语音版响度归一化
├── models/                # ONNX 模型文件（按用途分目录，支持运行时热切换）
│   ├── Model_A/           #   yolo11m_fatigue_fp16.onnx（必需，5 类疲劳，960 输入）
│   │                      #   + best_960.engine（TensorRT FP16，本机 4060 构建）/ model_A\ 训练报告与 .pt
│   ├── Model_B/           #   yolo11m_behavior_fp16_640.onnx（可选，phone/cigarette，640 输入）
│   │                      #   + _960 版与双 engine / model_B\ 训练报告与 .pt
│   └── baseline/          #   INNO-2 基线（face_baseline.npz 单文件持久化；
│                          #     autoencoder.pth/stats.npy 为 09-25 改造前遗留）
└── assets/                # 音频等静态资源
    └── sounds/            # 报警音频（warning/danger/critical/baseline_done.wav，
                           #  24kHz 单声道；响度递进 WARNING<DANGER<CRITICAL；
                           #  voice/ 为中文语音版可切换；original_backup/ 为原素材备份）
```

---

## 环境搭建

### 1. conda 环境

```bash
conda create -n fatigue python=3.12 -y
conda activate fatigue
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

核心依赖：
- `numpy`, `opencv-python`（图像处理）
- `onnxruntime`（ONNX 推理）
- `pygame`（音频报警）
- `PySide6`（GUI）
- `pyyaml`（配置解析）
- `pyserial`（物理 IO，可选）
- `pytest`（测试）

可选依赖：
- `onnxruntime-gpu`（GPU 推理，替代 `onnxruntime`）

### 3. GPU 部署说明

**切换 GPU 推理（CUDA 12.x 稳定线，唯一支持）**：

```bash
# CUDA 12.x 稳定线（无 torch 配方，2026-09-25 起 INNO-2 零 torch 依赖）
pip uninstall onnxruntime onnxruntime-gpu torch -y
pip install onnxruntime-gpu==1.26.0
# Windows 必需：补装 CUDA 12 运行时库（否则 CUDA provider 缺 DLL 静默回退 CPU）
pip install "nvidia-cublas-cu12>=12.0" "nvidia-cudnn-cu12>=9.0" nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12
```

也可用一键脚本（自动处理）：`scripts/setup_env.ps1`（Windows）/ `bash scripts/setup_env.sh`（Linux）。

> ⚠️ **实装版本与文档钉版不一致（2026-09-18 核实）**：本机现装 `onnxruntime-gpu 1.22.0`，
> 非上文钉的 1.26.0。原因是 `nvidia-modelopt 0.46.1` 在 Windows AMD64 上通过其 `onnx`
> extra **精确钉版** `onnxruntime-gpu==1.22.0`——2026-09-13 安装 modelopt/onnxslim 系
> 导出工具链时把 1.26.0 静默覆盖，**非本项目有意降级**。
> **实测 1.22.0 下 CUDA 正常**（torch 先导入 → session 取到 CUDAExecutionProvider，
> `--dry-run` 报 Backend.CUDA），故维持现状、不必重装；若按上文重装 1.26.0，之后任何
> 再次安装 modelopt 系工具的动作都会把它拉回 1.22.0。本项目不依赖 1.26 特有功能。
>
> ✅ **2026-10-16 更新**：本机已装回 **`onnxruntime-gpu 1.26.0`**（与文档钉版一致），
> 同时装入 torch 2.14.1+cu126 / ultralytics 8.4.174 / tensorrt-cu12 10.16（用于本地验证与
> engine 导出，演示代码仍不 import torch）。装回后 CUDA provider 验证正常；
> ⚠️ 若日后安装 modelopt 系工具，注意它会把 onnxruntime-gpu 拉回 1.22.0。

系统会自动检测 CUDAExecutionProvider 并**真实验证**（创建 session 确认实际生效）：GPU 可用则用 GPU，加载失败时如实回退 CPU。

**RTX 4060 推荐配置**：
- Ada Lovelace SM 8.9，完整支持 CUDA 12.x（此线为唯一推荐稳定组合）
- **不装 torch**（2026-09-25 起 INNO-2 零 torch 依赖；其 CUDA DLL 反而会干扰 onnxruntime-gpu 的版本判断）
- 注意：`get_available_providers()` 只代表编译支持，不代表运行时可用；以真实验证输出为准
- 显存 ≥ 6GB（Model A 960 输入 + Model B 640 输入）
- 完整版本矩阵见 `requirements.txt` 顶部注释

**为什么选择 CUDA 12 而不是 CUDA 13？**（2026-08 实测结论）

> 1. **PyPI 运行时包生态不完整**：CUDA 13 的 nvidia 运行时 pip 包（如 `nvidia-cublas-cu13`）在 PyPI 上不齐全，
>    无法像 CUDA 12 那样通过 `nvidia-*-cu12` 系列独立补齐运行时库；
> 2. **onnxruntime-gpu ≥1.27 依赖 PyTorch 自带 CUDA 库**：1.27 起官方设计为复用 PyTorch 的 CUDA 13
>    DLL/.so，且 torch 版本必须精确匹配（PyPI 默认版 2.13+）。一旦 torch 仍是 cu126（CUDA 12），
>    onnxruntime 1.27 的 CUDA provider 会因找不到 `cublasLt64_13.dll` 等库而**静默回退 CPU**；
> 3. **4060 实测踩坑**：部署时环境一度为“onnxruntime 1.27（CUDA 13 构建）+ torch cu126”，
>    干运行报 `cublasLt64_13.dll missing` 并回退 CPU；回归 CUDA 12 线（1.26 + cu126 + cu12 包）后稳定运行；
> 4. **CUDA 12 线可独立加载、互不依赖**：onnxruntime-gpu 1.26 + torch cu126 + nvidia-cu12 运行时包，
>    三者 CUDA 主版本一致，运行时库可独立加载（不依赖 import torch 的先后顺序），部署链路最短；
> 5. **性能无差别**：RTX 4060（Ada SM 8.9）对 CUDA 12.x 完整支持，本场景下与 CUDA 13 无性能差异。
>
> 结论：CUDA 12 稳定线是当前依赖生态下最可靠、最易部署的组合；CUDA 13 线待 PyPI 运行时包补齐后再评估。

### 4. 模型文件

将 `yolo11m_fatigue_fp16.onnx` 放入 `models/Model_A/`，`yolo11m_behavior_fp16_640.onnx` 放入 `models/Model_B/`（目录即用途：A 为疲劳检测、B 为行为检测，GUI「选择模型」按目录列出候选）。Model B 缺失时系统退化为纯疲劳检测。
> 2026-10-16 起在用模型即为上述文件（2026-10 新训练版）；旧版 `.pt`、TensorRT 引擎
> （`best_960.engine` 等）与训练报告已在历史版本中留档。

> 改模型或调整目录后跑一次 `python run.py --dry-run`，确认输出 `Backend.CUDA`：
> 后端探测需要在 `models/` 或其一级子目录找到 .onnx 才能做真实验证
> （2026-09-18 修复：原实现只扫 `models/` 根目录，模型迁入子目录后探测不到，会谎报 Backend.CPU）。

---

## 启动方法

```bash
cd 疲劳驾驶检测系统/
```

### 实时摄像头检测（默认）
```bash
python run.py
```

### 视频文件回放
```bash
python run.py --video path/to/video.mp4
```

### 仅基线采集（INNO-2 校准）
```bash
# 已有基线时跳过
python run.py --calibrate-only

# 强制重新采集（换驾驶员/换模型后使用；覆盖已有基线）
python run.py --calibrate-only --recalibrate
```

> **重新采集基线的三条路径**：① 上面第二条命令；② `python run.py --recalibrate`
> （GUI 启动即复位基线状态，点「开始检测」重新采集）；③ 界面上的「重新校准」按钮。
> 旧基线在新采集成功写入前一直保留在磁盘，采集失败（无人脸/超时/相机不可用）可兜底。

### 干运行（配置校验 + 模型加载测试，不启动 GUI）
```bash
python run.py --dry-run
```

### 指定配置文件
```bash
python run.py --config custom_config.yaml
```

---

## 测试方法

### 运行全部单元测试
```bash
python -m pytest tests/ -v
```

### 运行冒烟测试
```bash
python scripts/smoke_test.py
```

> 提示：Windows 上若 pytest 报 `pytest-current` 的 `PermissionError`，属 pytest 清理 NTFS junction 的已知缺陷（不影响结果），
> 可用 `cmd /c 'rmdir /s /q "%TEMP%\pytest-of-%USERNAME%"'` 清除后重跑，或加 `--basetemp` 参数。

### 测试覆盖范围

| 测试文件 | 覆盖模块 | 说明 |
|----------|----------|------|
| `test_config.py` | config | 加载/校验/阈值约束/越界 |
| `test_preprocess.py` | preprocess | 亮度计算/4级场景分类/CLAHE/输出不变量/模糊评分 |
| `test_temporal.py` | temporal_engine | PERCLOS/眨眼率（满窗密度）/行为持续/状态机/reset/模糊帧不写入/高帧率时间窗 |
| `test_alarm.py` | alarm | 冷却重播/振荡约束/静音/降级不播 |
| `test_fps_meter.py` | fps_meter | tick/fps 统计 |
| `test_cross_modal_attention.py` | cross_modal_attention | 5条规则/禁用/attention_active |
| `test_baseline.py` | baseline | 融合加权/阈值分级/escalation/PERCLOS 支持约束/异常分重定中心 |
| `test_detector.py` | detector | get_scores/boxes_of/letterbox/NMS（含跨模型 skip 回归）/IoU |
| `test_multi_person.py` | detector | 多人防误检三层过滤 + face 兜底锚点 + 主驾侧位置先验（含宽框吞脸回归） |
| `test_geometry_verifier.py` | geometry_verifier | INNO-3 四特征/三态判定/PENDING 中性化/同类最高置信跟踪/尺度归一化/时间制 latch |
| `test_mouth_geometry.py` | geometry_verifier+pipeline | 哈欠几何验证：形状门/位置门/SHAPE_FAIL 清零/ABSENT 桥接/香烟驳回/确认平滑（管线级红→绿） |
| `test_motion_blur.py` | pipeline+preprocess | 模糊拒帧/时序保护/超限强制采样 |
| `test_inno1_wiring.py` | pipeline | 协同注意力规则 1/4/5 接线 + 规则2 灵敏度阈值 + 升级 2s 迟滞 |
| `test_async_models.py` | pipeline+detector | 模型后台加载/热切换并发保护（任务代数+串行锁，红测锁定旧行为） |
| `test_time_based_debounce.py` | pipeline+temporal | R3 去抖时间制（30/25/5fps 语义恒定） |
| `test_logging_setup.py` | logging_setup | 日志传播到根 handler（src.* 记录落盘） |
| `test_physical_io.py` | physical_io | active_low 反转 + 等级命令映射 |
| `test_camera_auto_scan.py` | pipeline | 摄像头实时扫描/自动接入/拔插恢复/节流 |
| `test_gui_status_rows.py` | gui | 状态卡行顺序（眨眼率位置）/模型A·B 短名一致（离屏渲染） |

测试已 mock 掉 pygame/onnxruntime/serial（pyserial），可在无 GPU/无模型/无硬件环境下运行。

---

## 配置说明

完整配置见 `config.yaml`，以下为关键项：

### 分层推理 (`models.hierarchical_inference`)
```yaml
hierarchical_inference:
  enabled: true            # 默认开启：A全图→face ROI→B仅ROI
  model_b_interval_frames: 1  # Model B 每帧运行，与 Model A 频率一致
  hand_expand_w: 0.3       # 手部ROI水平扩展比例
  hand_expand_h: 1.5       # 手部ROI垂直扩展比例
```

### PERCLOS 阈值 (`temporal`)
```yaml
perclos_warn_threshold: 0.25
perclos_danger_threshold: 0.35
perclos_critical_threshold: 0.50
behavior_duration_sec: 5.0    # 行为持续判定改用时间（秒）
```

### 报警冷却/重播 (`alarm.cooldown`)
```yaml
cooldown:              # 同等级两次播放的最小间隔（升高或同级持续超冷却即重播）
  WARNING: 8.0
  DANGER: 7.0
  CRITICAL: 3.0
```
约束：CRITICAL ≤ DANGER ≤ WARNING（严重报警冷却更短，允许更频繁触发）。
持续处于某等级时按该等级冷却周期重播（如持续 CRITICAL 每 3s），升级同受冷却约束
（等级振荡不会连发），回落静默。

### 物理 IO (`physical_io`)
```yaml
physical_io:
  enabled: true          # 2026-08-28 W5 硬件联调通过（CH340 + 继电器）
  port: "auto"           # auto=自动扫描CH340 COM口
  active_low: false      # 低电平触发反转（2026-09-18 实现）；实际接线为低电平触发时置 true
  led_mapping:
    WARNING: "yellow"
    DANGER: "yellow_red"
    CRITICAL: "red_flash"
```

### INNO-1 协同注意力 (`cross_modal_attention`)
```yaml
enabled: true
phone_threshold: 0.60     # 手机触发阈值
eye_threshold: 0.70       # 闭眼持续触发阈值
eye_closed_modifier: 0.18 # 闭眼敏感度降低量
alarm_escalation_enabled: true
```

### INNO-2 个性化基线 (`personal_baseline`)
```yaml
enabled: true
collection_duration_sec: 30.0
fusion:
  ae_weight: 0.6          # 基线异常分权重（INNO-2 统计基线，键名沿用历史）
  perclos_weight: 0.4     # PERCLOS 权重
  warn_threshold: 0.65
  danger_threshold: 0.75
  critical_threshold: 0.85
```

### 多人防误检 (`models.multi_person_filter`)
```yaml
multi_person_filter:
  enabled: true             # 多人防误检：只锁定主驾驶员
  face_iou_threshold: 0.05  # face 与主 person 的关联 IoU 阈值
  roi_expand_ratio: 0.30    # 眼口框关联判定的主 face 扩展比例
  driver_side: "auto"       # 可选位置覆盖：auto|right|left（默认 auto = 不做左右假设）
```
**默认判据是「就近」**：摄像头朝向主驾，主驾即画面中最近的 person/face（框面积最大）——
与取 `face_roi` 的「最大脸」准则同源；选定锚点后只保留该人脸的框与落在其扩展区内的眼口框，
副驾/后排人员不会污染疲劳判定与 INNO-2 基线（非主驾的框也不会画到界面上）。

> **为什么不用「最大置信度」**：实测双人场景下主驾与副驾的 person 置信度裕度只有约 5%（0.98 vs 0.93），主驾姿态一变、或模型在部分帧漏检主驾，锚点就会翻给副驾，副驾的眼口状态
> 随即顶替主驾参与疲劳判定。而「框更大者=离镜头更近=主驾」在实测素材上 40/40 帧成立。
> `driver_side` 是**可选覆盖**：只有当实际布局下「就近」仍锁错（例如副驾坐得更靠前）时，
> 才需要显式指定 right/left；默认为 `auto`，系统不对左右作任何假设。
> 用 `python scripts/diag_anchor.py` 可实时核对锚点是否落在主驾身上。

### INNO-3 几何验证 (`geometry_verification`)
```yaml
geometry_verification:
  enabled: true
  iou_near_face_threshold: 0.05     # 行为框与人脸 IoU 超此值 → 贴近面部
  center_dist_face_ratio: 1.2       # 中心距离/人脸高度 < 此值 → 贴近
  far_dist_face_ratio: 2.5          # 距离/人脸高度 > 此值 → 远处
  stationary_face_ratio: 0.04       # 跨帧位移/人脸高度 < 此值 → 静止（尺度无关）
  min_verified_frames: 3            # 连续 VERIFIED 帧数下限
  min_verified_sec: 0.10            # 连续 VERIFIED 时长下限（按帧率换算，高帧率自动加帧）
```
贴近面/手持 = 确认使用（VERIFIED）；远处静止 = 忽略（REJECTED）；其余观察（PENDING，
中性态：不清零不累计，单帧抖动不打断已累积的连续验证）。跨帧跟踪每类只取最高置信度框。

### 时序窗口与去抖 (`temporal`)
```yaml
eye_closed_debounce_sec: 0.065      # R3 闭眼去抖时长（30fps 下=2 帧；高帧率自动加帧、2 帧下限兜底）
blink_rate_window_sec: 60           # 眨眼率满窗密度估计窗口；未满窗不发布（GUI 显示"测量中"）
blink_rate_min_perclos_ratio: 0.5   # 低眨眼率需同向闭眼证据（× perclos_warn）——不单独报警
```
> **为什么低眨眼率不单独报警**：屏幕作业时人的正常眨眼率即降至 5-7 次/分钟
> （低于阈值 8.0），且 R1 双眼一致性 + R3 去抖会漏计快眨眼——单靠阈值必然误报。
> 现要求"确实观测到眨眼（rate>0）"且"已有闭眼苗头（PERCLOS ≥ 0.125）"两个
> 弱信号同向才判预警。

### 摄像头实时扫描 (`camera.auto_scan`)
```yaml
camera:
  device_id: 0                  # 优先使用该设备号
  auto_scan: true               # 无摄像头时后台实时扫描，插入后自动接入
  auto_scan_interval_sec: 2.0   # 扫描间隔（秒）
  max_scan_devices: 4           # 配置设备号无果时，额外扫描 0..N-1 号设备
```
启动时无摄像头也能正常打开软件（界面提示"正在实时扫描"）；插入摄像头后自动接入，
状态栏提示可点「开始检测」。拔掉摄像头自动转为无源模式，插回后自动恢复
（不再有原先最长约 55 秒的阻塞式重连导致界面卡死）。扫描顺序为
「配置设备号 → 0..N-1」，用于覆盖 USB 重插后的编号漂移。

### 动作模糊拒帧 (`motion_blur`)
```yaml
motion_blur:
  enabled: true
  laplacian_threshold: 33.0    # 640 宽缩放后的 Laplacian 方差低于此值 → 模糊帧（2026-08-20 实拍校准）
  max_consecutive_skip: 5      # 连续拒帧上限，超过强制推理一帧（防"失明"）
```
模糊帧不喂推理、不写入时序（PERCLOS 闭合段/行为计时不断裂）、画面保持上一帧结果。

---

## 已知限制

1. **CPU 推理慢**：Model A 960 输入 + Model B 640 输入在 CPU 上约 1~2s/帧（开发机实测，双模型合计），建议 RTX 4060+ GPU 部署
2. **eye_closed 类别精度**：小眼睛/戴眼镜/侧脸场景下闭眼检出率偏低，依赖于 Model A 的训练数据覆盖度
3. **cigarette 小目标**：Model B 为 yolo11m（无 P2 头），靠 ROI 裁剪放大目标；远距离/遮挡场景仍可能漏检
4. **基线采集依赖摄像头**：INNO-2 首次使用需 30 秒基线采集；基线未校准时不参与融合放大（纯 PERCLOS 判定）
4b. **启动预热约 9 秒**：模型加载 4.0s + 首次推理（CUDA/cuDNN 一次性初始化）5.2s。已放后台线程：窗口立即显示并出预览画面，就绪后状态栏提示可「开始检测」（未就绪时点击会记下意图、就绪后自动开始）
5. **物理 IO 需硬件**：USB 继电器+LED 需 CH340 串口硬件连接；无硬件时串口扫描失败会静默跳过
6. **Windows 环境下摄像头多路复用**：部分 USB 摄像头在 DirectShow 下可能需要 `platform_utils.py` 中的 backend 配置；本机实测 1080p 需 MJPG 编码（已默认开启），裸 YUY2 仅约 11fps
7. **模糊阈值需实拍校准**：`motion_blur.laplacian_threshold` 现为 33.0（2026-08-20 实拍校准，640 宽缩放后计算），换机/改分辨率/换内饰后需复校
8. **眨眼率满窗语义**：`blink_rate_window_sec: 60`——session 前 60 秒状态卡显示「测量中」属预期（证据不足不发布，也不触发低眨眼率 WARNING）
9. **多人防误检（已知取舍）**：
   - 主驾驶员 face 漏检（低头/侧脸/遮挡）时，眼口判定按保守策略处理——无 face 锚点确认归属时宁可不报，不误用副驾数据（安全方向取舍）
   - ~~主驾驶员锚定采用最大置信度 person；副驾更近镜头/光照更好时可能锁错~~ **已解决（2026-09-18）**：默认改为按「就近」（框更大者=离镜头更近=主驾）锚定，不再依赖置信度裕度、也不假设主驾在画面哪一侧；若某布局下副驾坐得更靠前导致仍锁错，可用 `multi_person_filter.driver_side`（right/left）做位置覆盖，并以 `scripts/diag_anchor.py` 核对
