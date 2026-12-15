# ============================================================
# 疲劳检测系统 — Windows 环境一键配置（CUDA 12.x 稳定线）
# ============================================================
# 2026-08 更新：仅保留 CUDA 12 稳定线。
#   原 CUDA 13 主线（onnxruntime-gpu>=1.27）已移除：
#   - PyPI 上 cu13 运行时包不完整（如 nvidia-cublas-cu13 无独立包）
#   - onnxruntime>=1.27 依赖 PyTorch 自带 CUDA 13 DLL，版本须精确匹配，
#     一旦对不上（如 torch 仍为 cu126）即静默回退 CPU，4060 实测踩坑
#   CUDA 12 线（onnxruntime-gpu 1.26 + torch cu126 + nvidia-cu12 包）
#   为 4060 实测稳定组合，DLL 可独立加载，不依赖 import torch。
# ============================================================

# 编码防御：确保 PowerShell 5.1 下中文正常（UTF-8 输出）
try { chcp 65001 | Out-Null } catch {}
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$OutputEncoding = [System.Text.Encoding]::UTF8


$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host ""
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host " 疲劳检测系统 环境配置 (Windows + GPU)" -ForegroundColor Cyan
Write-Host " CUDA 方案: 12.x 稳定线" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan

# ---- 0. 检查 conda ----
Write-Host "`n[0/5] 检查 conda..." -ForegroundColor Yellow
$conda = Get-Command conda -ErrorAction SilentlyContinue
if (-not $conda) {
    Write-Host "  ✗ 未找到 conda。请先安装 Miniconda: https://docs.conda.io/en/latest/miniconda.html" -ForegroundColor Red
    exit 1
}
Write-Host "  ✓ conda: $($conda.Source)"

# ---- 1. 创建/复用 conda 环境 ----
Write-Host "`n[1/5] 创建 conda 环境 fatigue (Python 3.12)..." -ForegroundColor Yellow
$exists = conda env list | Select-String -Pattern "^\s*fatigue\s"
if ($exists) {
    Write-Host "  环境已存在，跳过创建"
} else {
    conda create -n fatigue python=3.12 -y
    if ($LASTEXITCODE -ne 0) { Write-Host "  ✗ 创建失败" -ForegroundColor Red; exit 1 }
    Write-Host "  ✓ 已创建"
}

# ---- 2. 安装基础依赖 (CPU 版) ----
Write-Host "`n[2/5] 安装基础依赖..." -ForegroundColor Yellow
conda run -n fatigue pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "  ✗ 安装失败" -ForegroundColor Red; exit 1 }
Write-Host "  ✓ 基础依赖完成"

# ---- 3. 切换 GPU 推理（CUDA 12.x 稳定线）----
Write-Host "`n[3/5] 安装 onnxruntime-gpu + CUDA 运行时库..." -ForegroundColor Yellow
conda run -n fatigue pip uninstall onnxruntime -y | Out-Null
# CUDA 12.x 稳定线：onnxruntime-gpu 1.26（CUDA 12.8 构建），4060 实测稳定
conda run -n fatigue pip install onnxruntime-gpu==1.26.0
if ($LASTEXITCODE -ne 0) { Write-Host "  ✗ GPU 版安装失败" -ForegroundColor Red; exit 1 }
Write-Host "  ✓ onnxruntime-gpu 安装完成"

# Windows 必需：补装 CUDA 12 运行时库（nvidia-cu12 pip 包）。
# 不装的话 CUDAExecutionProvider 会因缺少 cublasLt/cudnn/cufft 等 DLL 而静默回退 CPU，
# 而 get_available_providers() 列表仍含 CUDA，干运行会误报 Backend.CUDA（假阳性）。
Write-Host "  · 安装 CUDA 12 运行时库 (nvidia-cu12 pip 包，Windows 必需)..." -ForegroundColor DarkGray
conda run -n fatigue pip install "nvidia-cublas-cu12>=12.0" "nvidia-cudnn-cu12>=9.0" nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-cuda-runtime-cu12 nvidia-cuda-nvrtc-cu12 nvidia-nvjitlink-cu12
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ⚠ CUDA 运行时库安装失败；GPU 推理可能不可用，请重跑本步骤或见 4060部署清单.md 1.4" -ForegroundColor Yellow
} else {
    Write-Host "  ✓ CUDA 运行时库"
}

# ---- 4. PyTorch GPU 版（cu126，与 onnxruntime 1.26 的 CUDA 主版本一致）----
Write-Host "`n[4/5] 安装 PyTorch GPU 版..." -ForegroundColor Yellow
conda run -n fatigue pip uninstall torch -y | Out-Null
# CUDA 12.x：从 PyTorch 官方源装 cu126（CUDA 12.6，向下兼容 12.x）
conda run -n fatigue pip install torch --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ⚠ PyTorch GPU 版安装失败，回退 CPU 版（基线引擎降级运行）" -ForegroundColor Yellow
    conda run -n fatigue pip install torch
} else {
    Write-Host "  ✓ PyTorch GPU 版"
}

# ---- 5. 验证 ----
Write-Host "`n[5/5] 验证环境..." -ForegroundColor Yellow
# 真实验证：创建 CUDA session 看实际生效的 provider（仅查列表会误报 CUDA）
conda run -n fatigue python -c "import onnxruntime, torch; s = onnxruntime.InferenceSession(r'models/yolov8m_fatigue.onnx', providers=[('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider']); print('onnxruntime:', onnxruntime.__version__); print('actual providers:', s.get_providers()); print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ⚠ 真实验证失败（模型未就位或 GPU 不可用），回退列表检查：" -ForegroundColor Yellow
    conda run -n fatigue python -c "import onnxruntime; print('providers list:', onnxruntime.get_available_providers())"
} else {
    Write-Host "  ✓ 真实验证通过：CUDAExecutionProvider 已生效" -ForegroundColor Green
}

Write-Host "`n==================================================" -ForegroundColor Green
Write-Host " 配置完成！下一步：" -ForegroundColor Green
Write-Host "   1. 验证干运行:  conda run -n fatigue python run.py --dry-run" -ForegroundColor Green
Write-Host "   2. 期望输出:    推理后端: Backend.CUDA" -ForegroundColor Green
Write-Host "   3. 启动检测:    conda run -n fatigue python run.py" -ForegroundColor Green
Write-Host "   4. 单元测试:    python -m pytest tests/ -q" -ForegroundColor Green
Write-Host "      (若报 pytest-current PermissionError：Windows 已知清理缺陷，不影响结果；" -ForegroundColor Green
Write-Host "       处理: cmd /c 'rmdir /s /q ""%TEMP%\pytest-of-%USERNAME%""' 后重跑，或加 --basetemp 参数)" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Green
