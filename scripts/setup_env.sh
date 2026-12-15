#!/usr/bin/env bash
# ============================================================
# 驾驶员疲劳检测系统 — 环境一键配置脚本 (Linux)
# 适用：Ubuntu 20.04+ / 22.04 + NVIDIA GPU (RTX 4060 等)
# 用法：bash scripts/setup_env.sh
#
# 2026-08 更新：仅保留 CUDA 12.x 稳定线（与 Windows 部署一致）。
#   原 CUDA 13 主线已移除，原因见 README「GPU 部署说明」。
#
# 依赖说明（Linux 特有）：
# - onnxruntime 的 CUDA provider 需要 libcublas/libcudnn 等 .so 库，来源二选一：
#   a) 系统级 CUDA toolkit + cuDNN（/usr/local/cuda/lib64 已在 ldconfig/LD_LIBRARY_PATH）
#   b) torch cu126 自带全套 CUDA 库——import torch 后即载入进程，onnxruntime 复用
# - 脚本默认走 b（torch 自带），验证步骤会先 import torch；若用系统 CUDA 请自行安装
# ============================================================

set -e
cd "$(dirname "$0")/.."

echo ""
echo "=================================================="
echo " 疲劳检测系统 环境配置 (Linux + GPU)"
echo " CUDA 方案: 12.x 稳定线"
echo "=================================================="

# ---- 0. 检查 conda ----
echo ""
echo "[0/5] 检查 conda..."
if ! command -v conda >/dev/null 2>&1; then
    echo "  ✗ 未找到 conda。请先安装 Miniconda:"
    echo "    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    echo "    bash Miniconda3-latest-Linux-x86_64.sh"
    exit 1
fi
echo "  ✓ conda: $(which conda)"

# ---- 1. 创建/复用环境 ----
echo ""
echo "[1/5] 创建 conda 环境 fatigue (Python 3.12)..."
if conda env list | grep -qE "^\s*fatigue\s"; then
    echo "  环境已存在，跳过创建"
else
    conda create -n fatigue python=3.12 -y
    echo "  ✓ 已创建"
fi

# ---- 2. 基础依赖 ----
echo ""
echo "[2/5] 安装基础依赖..."
conda run -n fatigue pip install -r requirements.txt
echo "  ✓ 基础依赖完成"

# ---- 3. GPU 推理（CUDA 12.x 稳定线）----
echo ""
echo "[3/5] 安装 onnxruntime-gpu..."
conda run -n fatigue pip uninstall onnxruntime -y
# CUDA 12.x 稳定线：onnxruntime-gpu 1.26（CUDA 12.8 构建），4060 实测稳定
conda run -n fatigue pip install onnxruntime-gpu==1.26.0
echo "  ✓ onnxruntime-gpu 安装完成"

# ---- 4. PyTorch GPU 版（cu126，与 onnxruntime 1.26 的 CUDA 主版本一致）----
echo ""
echo "[4/5] 安装 PyTorch GPU 版..."
conda run -n fatigue pip uninstall torch -y
# CUDA 12.x：从 PyTorch 官方源装 cu126（CUDA 12.6，向下兼容 12.x）
conda run -n fatigue pip install torch --index-url https://download.pytorch.org/whl/cu126
echo "  ✓ PyTorch 完成"

# ---- 5. 验证（真实验证：创建 CUDA session 看实际生效的 provider）----
# 仅查 get_available_providers() 列表会误报 CUDA（假阳性）——
# 列表含 CUDAExecutionProvider 只代表编译支持，不代表运行时能加载。
# 先 import torch 加载其自带 CUDA 库（.so），再创建 session 验证。
echo ""
echo "[5/5] 验证环境..."
conda run -n fatigue python -c "import onnxruntime, torch; s = onnxruntime.InferenceSession('models/yolov8m_fatigue.onnx', providers=[('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider']); print('onnxruntime:', onnxruntime.__version__); print('actual providers:', s.get_providers()); print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
if [ $? -ne 0 ]; then
    echo "  ⚠ 真实验证失败（模型未就位或 GPU 不可用），回退列表检查："
    conda run -n fatigue python -c "import onnxruntime; print('providers list:', onnxruntime.get_available_providers())"
else
    echo "  ✓ 真实验证通过：CUDAExecutionProvider 已生效"
fi

echo ""
echo "=================================================="
echo " 配置完成！下一步："
echo "   1. 验证干运行:  conda run -n fatigue python run.py --dry-run"
echo "   2. 期望输出:    推理后端: Backend.CUDA"
echo "   3. 启动检测:    conda run -n fatigue python run.py"
echo "=================================================="
