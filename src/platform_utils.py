"""
跨平台工具模块：摄像头后端、路径处理、平台探测。
"""

from __future__ import annotations

import platform
from enum import Enum, auto
from pathlib import Path
from typing import Optional


class Platform(Enum):
    WINDOWS = auto()
    LINUX = auto()
    MACOS = auto()


class Backend(Enum):
    CUDA = "cuda"
    CPU = "cpu"
    TENSORRT = "tensorrt"


def get_platform() -> Platform:
    """返回当前运行平台。"""
    system = platform.system()
    if system == "Windows":
        return Platform.WINDOWS
    elif system == "Linux":
        return Platform.LINUX
    elif system == "Darwin":
        return Platform.MACOS
    raise RuntimeError(f"未知平台: {system}")


def _register_nvidia_pip_dll_dirs() -> None:
    """把 pip 安装的 nvidia-*-cu12 包的各 bin 目录注册进 Windows DLL 搜索路径。

    2026-09-27 Windows 实测触发：cuDNN 9 的子库（如 cudnn_engines_tensor_ir64_9.dll）
    由 cudnn64_9.dll 在图构建时**惰性加载**，走标准 Windows 搜索路径——既不认
    ort.preload_dlls() 的预载，也不继承父库自身被加载的目录。缺目录时报
    ``CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED``，Conv 节点全部执行失败
    （session 仍报 CUDA，dry-run 的后端探测发现不了）。旧环境靠 import torch
    注册 CUDA DLL 目录兜住；INNO-2 改造后环境无 torch，须在此显式注册。

    PATH 前插（覆盖普通 LoadLibrary 搜索）+ add_dll_directory（覆盖
    LOAD_LIBRARY_SEARCH_* 方式加载）双保险；幂等可重入；非 Windows 空操作。
    """
    import os
    import site
    import sys

    if sys.platform != "win32":
        return
    roots = set(site.getsitepackages())
    try:
        roots.add(site.getusersitepackages())
    except Exception:
        pass
    dirs: list = []
    for root in roots:
        nv = Path(root) / "nvidia"
        if not nv.is_dir():
            continue
        for pkg in nv.iterdir():
            bindir = pkg / "bin"
            if bindir.is_dir():
                dirs.append(str(bindir))
    if not dirs:
        return
    prefix = os.pathsep.join(dirs) + os.pathsep
    if not os.environ.get("PATH", "").startswith(prefix):
        os.environ["PATH"] = prefix + os.environ.get("PATH", "")
    for d in dirs:
        try:
            os.add_dll_directory(d)
        except OSError:
            pass


def _preload_cuda_dlls() -> None:
    """预加载 CUDA 运行时 DLL，避免 CUDA provider 静默回退 CPU。

    onnxruntime-gpu>=1.27（CUDA 13 构建）官方设计为复用 PyTorch 自带
    的 CUDA/cuDNN DLL：先 import torch 或调用 ort.preload_dlls() 使 DLL
    就位，否则 CUDAExecutionProvider 会因找不到 DLL 而静默回退 CPU。
    CUDA 12 线（补装 nvidia pip 包）不受影响，此调用为幂等保险。

    2026-09-27：无 torch 环境下 cuDNN 子库惰性加载仍会缺目录（见
    _register_nvidia_pip_dll_dirs 的说明），故在 ort 预载前先显式注册
    pip nvidia 包的 bin 目录——这是无 torch 环境的关键路径。
    """
    try:
        import torch  # noqa: F401  触发 torch 加载其 CUDA DLL 目录
    except Exception:
        pass
    _register_nvidia_pip_dll_dirs()
    try:
        import onnxruntime as ort
        ort.preload_dlls()
    except Exception:
        pass


def detect_backend(model_path: Optional[Path] = None) -> Backend:
    """探测可用的推理后端（真实验证，而非仅看 provider 列表）。

    仅凭 ``ort.get_available_providers()`` 判断存在假阳性：列表包含
    CUDAExecutionProvider 只代表 onnxruntime 编译进了该 provider，
    并不代表运行时能真正加载（Windows 上缺 nvidia DLL 时会静默回退 CPU）。
    因此这里优先用真实模型创建 session，以实际生效的 provider 为准。

    Args:
        model_path: 用于验证的 ONNX 模型路径；为 None 时自动在项目
            models/ 目录里找一个 .onnx。找不到模型时才退回列表检查
            （此时结果仅供参考）。

    优先级: CUDA > TensorRT > CPU
    """
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
    except ImportError:
        return Backend.CPU

    has_cuda = "CUDAExecutionProvider" in providers
    has_trt = "TensorrtExecutionProvider" in providers
    if not has_cuda and not has_trt:
        return Backend.CPU

    if has_cuda:
        _preload_cuda_dlls()

    probe = model_path
    if probe is None:
        probe = _find_probe_model()
    if probe is not None and probe.exists():
        try:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.log_severity_level = 3  # 抑制 CUDA 加载失败的噪音日志
            if has_cuda:
                sess = ort.InferenceSession(
                    str(probe), sess_options=so,
                    providers=[
                        ("CUDAExecutionProvider", {"device_id": 0}),
                        "CPUExecutionProvider",
                    ],
                )
                if "CUDAExecutionProvider" in sess.get_providers():
                    return Backend.CUDA
                return Backend.CPU
            if has_trt:
                sess = ort.InferenceSession(
                    str(probe), sess_options=so,
                    providers=["TensorrtExecutionProvider", "CPUExecutionProvider"],
                )
                if "TensorrtExecutionProvider" in sess.get_providers():
                    return Backend.TENSORRT
                return Backend.CPU
        except Exception:
            # 创建失败说明该 provider 实际不可用，如实报 CPU
            return Backend.CPU

    # 没有可用模型验证时，保守返回 CPU 并警告（宁可低报也不虚报 CUDA）
    import logging
    logging.getLogger(__name__).warning(
        "detect_backend: 未找到可用于真实验证的 ONNX 模型，保守判定为 Backend.CPU"
    )
    return Backend.CPU


def _find_probe_model() -> Optional[Path]:
    """在项目 models/ 目录中找一个 .onnx 模型用于真实验证。

    搜索根目录与一级子目录（2026-09-16 起模型为 models/Model_A|Model_B/
    布局），并优先取生产 Model_A（与运行时同款）——原实现只 glob 根目录，
    模型迁入子目录后恒返回 None，detect_backend 遂以"无模型可验证"保守报
    Backend.CPU（实际 GPU 可用），让 `--dry-run` 与 W3 录制前"必须显示
    Backend.CUDA"的检查单产生假警报。
    """
    models_dir = get_project_root() / "models"
    if not models_dir.is_dir():
        return None
    candidates = [
        *sorted(models_dir.glob("*.onnx")),
        *sorted(models_dir.glob("*/*.onnx")),
    ]
    for p in sorted(candidates, key=lambda q: (q.parent.name != "Model_A", str(q))):
        return p
    return None


def get_camera_backend() -> int:
    """返回 OpenCV 摄像头后端 API。

    Windows: DSHOW
    Linux: V4L2
    macOS: AVF
    """
    import cv2
    plat = get_platform()
    if plat == Platform.WINDOWS:
        return cv2.CAP_DSHOW
    elif plat == Platform.LINUX:
        return cv2.CAP_V4L2
    elif plat == Platform.MACOS:
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def get_default_serial_port() -> str:
    """返回平台默认串口模式。

    Windows: auto 扫描 COM 口
    Linux: /dev/ttyUSB0
    """
    plat = get_platform()
    if plat == Platform.WINDOWS:
        return "auto"
    elif plat == Platform.LINUX:
        return "/dev/ttyUSB0"
    return "/dev/tty.usbserial"


def get_project_root() -> Path:
    """返回项目根目录。"""
    return Path(__file__).resolve().parent.parent


def safe_imwrite(path, img) -> bool:
    """跨中文路径安全的图片保存。

    cv2.imwrite 在 Windows 中文路径下静默失败（返回 False 不写文件，
    OpenCV 4/5 实测一致）；项目路径含中文时，评审截帧等保存
    必须走 imencode + open。
    """
    from pathlib import Path as _P
    import cv2
    try:
        p = _P(path)
        ext = p.suffix or ".jpg"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.write(buf.tobytes())
        return True
    except Exception:
        return False
