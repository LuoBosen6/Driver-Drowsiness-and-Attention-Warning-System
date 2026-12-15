"""
双模型检测器模块：YOLOv8 ONNX 推理。
从原 src/detector.py 重构——后端探测与推理分离，分层 ROI 推理默认开启。

Model A: 疲劳检测（face/eye_closed/mouth_open/eye_open/person）, 输入 960
Model B: 行为检测（phone/cigarette）, yolo11m v2（无 P2）, 输入 640
输入尺寸从 ONNX session 实际读取（_read_input_size），不写死。
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("fatigue_detection")


# ============================================================
# 数据结构
# ============================================================

class DetectionResult:
    """单次推理结果。"""

    def __init__(
        self,
        boxes: np.ndarray,       # (N, 4) xyxy 原图坐标
        scores: np.ndarray,      # (N,)
        class_ids: np.ndarray,   # (N,)
        class_names: List[str],  # 模型全部类别名（与模型定义一致）
        face_roi: Optional[tuple] = None,
        inference_time_ms: float = 0.0,
        model_b_skipped: bool = False,
        box_verdicts: Optional[Dict[int, str]] = None,  # INNO-3 几何判定（索引→VERIFIED/REJECTED/PENDING）
    ):
        self.boxes = boxes
        self.scores = scores
        self.class_ids = class_ids
        self.class_names = class_names
        self.face_roi = face_roi
        self.inference_time_ms = inference_time_ms
        self.model_b_skipped = model_b_skipped
        self.box_verdicts = box_verdicts or {}

    def __len__(self) -> int:
        return len(self.boxes)

    def get_scores(self) -> Dict[str, float]:
        """返回每类别的最高置信度（缺失类别补 0.0）。"""
        result = {name: 0.0 for name in self.class_names}
        for cls_id, score in zip(self.class_ids, self.scores):
            if 0 <= cls_id < len(self.class_names):
                name = self.class_names[int(cls_id)]
                if score > result[name]:
                    result[name] = float(score)
        return result

    def boxes_of(self, class_name: str) -> List[tuple]:
        """返回指定类别的所有 bbox（原图 xyxy）。"""
        out = []
        for cls_id, box in zip(self.class_ids, self.boxes):
            if 0 <= cls_id < len(self.class_names) and self.class_names[int(cls_id)] == class_name:
                out.append(tuple(int(v) for v in box))
        return out

    # ------------------------------------------------------------
    # 旧版 GUI 兼容层：提供 detections 列表（{bbox, class_name, confidence}）
    # 供从备份移植的 src/gui.py（render_detections 等）直接使用。
    # ------------------------------------------------------------

    @property
    def detections(self) -> List["Detection"]:
        """返回旧版 GUI 兼容的检测对象列表。"""
        return [
            Detection(
                class_id=int(cls_id),
                class_name=self.class_names[int(cls_id)] if 0 <= cls_id < len(self.class_names) else "unknown",
                confidence=float(conf),
                bbox=(int(b[0]), int(b[1]), int(b[2]), int(b[3])),
                model_source="",
                verdict=self.box_verdicts.get(i, ""),
            )
            for i, (cls_id, conf, b) in enumerate(zip(self.class_ids, self.scores, self.boxes))
        ]


class Detection:
    """旧版 GUI 兼容的检测对象（dataclass 风格）。"""

    __slots__ = ("class_id", "class_name", "confidence", "bbox", "model_source", "verdict")

    def __init__(self, class_id: int, class_name: str, confidence: float,
                 bbox: tuple, model_source: str = "", verdict: str = ""):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox
        self.model_source = model_source
        self.verdict = verdict


# ============================================================
# 双模型检测器
# ============================================================

class DualModelDetector:
    """双模型 ONNX 检测器，支持分层 ROI 推理与并行推理。"""

    def __init__(self, config: dict):
        self.config = config
        self.model_a_path = Path(config["models"]["model_a"]["path"])
        self.model_b_path = Path(config["models"]["model_b"]["path"])
        self.model_a_classes = config["models"]["model_a"]["classes"]
        self.model_b_classes = config["models"]["model_b"]["classes"]
        self.conf_a = float(config["models"]["model_a"]["conf_threshold"])
        self.iou_a = float(config["models"]["model_a"]["iou_threshold"])
        self.conf_b = float(config["models"]["model_b"]["conf_threshold"])
        self.iou_b = float(config["models"]["model_b"]["iou_threshold"])

        hier = config["models"].get("hierarchical_inference", {})
        self.hierarchical_enabled = bool(hier.get("enabled", True))
        self.hand_expand_w = float(hier.get("hand_expand_w", 0.3))
        self.hand_expand_h = float(hier.get("hand_expand_h", 1.5))

        self._session_a: Any = None
        self._session_b: Any = None
        self._executor = ThreadPoolExecutor(max_workers=2)

        # 输入尺寸：Model A 960（小目标收益大），Model B 640（ROI 内目标已放大）
        self._input_size_a = 960
        self._input_size_b = 640

        # letterbox 参数缓存（坐标映射用）
        self._lb_scale_a = 1.0
        self._lb_pad_a = (0, 0)
        self._lb_scale_b = 1.0
        self._lb_pad_b = (0, 0)

        # GPU 状态与回退标记
        self._gpu_available = False
        self._cpu_fallback_a = False
        self._cpu_fallback_b = False

        # 动态参数（INNO-1 反馈回路）
        self._phone_iou_threshold: Optional[float] = None

        # 多人防误检（主驾驶员锁定）
        mpf = config["models"].get("multi_person_filter", {})
        self.multi_person_filter_enabled = bool(mpf.get("enabled", True))
        self.mpf_face_iou_threshold = float(mpf.get("face_iou_threshold", 0.05))
        self.mpf_roi_expand_ratio = float(mpf.get("roi_expand_ratio", 0.30))
        # 主驾驶侧先验（2026-09-18）：right|left|auto——主驾在画面哪一侧
        self.mpf_driver_side = str(mpf.get("driver_side", "auto")).strip().lower()

        # 眼部同帧去重（2026-10-26）：低头时 Model A 异眼共帧输出 open+closed，
        # 伪闭眼污染 PERCLOS（详见 _dedup_eye_closed docstring）
        dedup = config["models"].get("eye_dedup", {})
        self.eye_dedup_enabled = bool(dedup.get("enabled", True))
        self.eye_dedup_grace_frames = int(dedup.get("grace_frames", 3))
        self._eye_cofire_run = 0

        self._frame_id = 0

    # --------------------------------------------------------
    # 模型加载
    # --------------------------------------------------------

    def load_models(self) -> bool:
        """加载两个 ONNX 模型，GPU→CPU 自动回退。

        Returns:
            True 如果 Model A 加载成功（Model B 缺失时仅警告）。
        """
        import onnxruntime as ort
        try:
            available = ort.get_available_providers()
        except Exception:
            available = []
        self._gpu_available = "CUDAExecutionProvider" in available
        if self._gpu_available:
            # onnxruntime-gpu>=1.27 官方设计复用 PyTorch 的 CUDA DLL：
            # 预加载 torch，避免 CUDA provider 因缺 DLL 静默回退 CPU
            try:
                from src.platform_utils import _preload_cuda_dlls
                _preload_cuda_dlls()
            except Exception:
                pass

        ok = True
        # Model A（必需）
        try:
            self._session_a = self._create_session(ort, self.model_a_path, "A")
            # 以实际生效的 provider 为准：仅靠 get_available_providers() 列表判断
            # 会在 nvidia 运行库缺失时误报 CUDA（实际已静默回退 CPU）
            self._gpu_available = (
                self._session_a is not None
                and "CUDAExecutionProvider" in self._session_a.get_providers()
            )
        except Exception as e:
            logger.error("Model A 加载失败: %s", e)
            self._session_a = None
            ok = False
            # Model A 失败时不能再声称 GPU 可用（避免状态残留误导 Model B 与状态统计）
            self._gpu_available = False

        # Model B（可选：缺失时系统退化为纯疲劳检测）
        if self.model_b_path.exists():
            try:
                self._session_b = self._create_session(ort, self.model_b_path, "B")
                # 只要任一模型实际跑在 CUDA 上就保留 GPU 状态
                if self._session_b is not None:
                    self._gpu_available = self._gpu_available or (
                        "CUDAExecutionProvider" in self._session_b.get_providers()
                    )
            except Exception as e:
                logger.warning("Model B 加载失败（仅运行疲劳检测）: %s", e)
                self._session_b = None
        else:
            # Model B 缺失 = 关闭（GUI 状态卡已显示「未启用」，不再刷日志）
            self._session_b = None

        # 从模型读取真实输入尺寸（不再写死）
        if self._session_a is not None:
            self._input_size_a = self._read_input_size(self._session_a, "A")
        if self._session_b is not None:
            self._input_size_b = self._read_input_size(self._session_b, "B")
        logger.info(
            "模型输入尺寸: A=%dx%d, B=%dx%d",
            self._input_size_a, self._input_size_a,
            self._input_size_b, self._input_size_b,
        )

        return ok

    def swap_models(self, model_a_path: Optional[str], model_b_path: Optional[str]) -> bool:
        """运行时热替换模型（None = 不启用该模型）。

        与 load_models 的区别：允许 Model A 缺席（纯预览模式），
        且不重复预加载 CUDA DLL（进程内已就绪）。

        Returns:
            True 表示无加载错误（A 未启用不算错误）。
        """
        import onnxruntime as ort

        ok = True
        if model_a_path is None:
            self._session_a = None
            logger.info("Model A 已停用（不启用）")
        else:
            try:
                self.model_a_path = Path(model_a_path)
                self._session_a = self._create_session(ort, self.model_a_path, "A")
                if self._session_a is not None:
                    self._input_size_a = self._read_input_size(self._session_a, "A")
                    self._gpu_available = (
                        "CUDAExecutionProvider" in self._session_a.get_providers()
                    )
            except Exception as e:
                logger.error("Model A 切换失败: %s", e)
                self._session_a = None
                ok = False

        if model_b_path is None:
            self._session_b = None
            logger.info("Model B 已停用（不启用）")
        else:
            try:
                self.model_b_path = Path(model_b_path)
                if self.model_b_path.exists():
                    self._session_b = self._create_session(ort, self.model_b_path, "B")
                    if self._session_b is not None:
                        self._input_size_b = self._read_input_size(self._session_b, "B")
                else:
                    logger.warning("Model B 文件不存在: %s", self.model_b_path)
                    self._session_b = None
            except Exception as e:
                logger.warning("Model B 切换失败（仅运行疲劳检测）: %s", e)
                self._session_b = None

        self.warmup(2)
        return ok

    @staticmethod
    def _read_input_size(session, label: str) -> int:
        """从 ONNX session 读取模型固定输入尺寸。"""
        shape = session.get_inputs()[0].shape
        try:
            if len(shape) == 4 and shape[2] is not None:
                return int(shape[2])
        except (TypeError, ValueError):
            pass
        logger.warning("Model %s 输入尺寸未知，默认 640", label)
        return 640

    def _create_session(self, ort, model_path: Path, label: str):
        """创建 ONNX session，GPU 失败时回退 CPU。"""
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if self._gpu_available:
            try:
                cuda_opts = {
                    "device_id": 0,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "gpu_mem_limit": 6 * 1024 * 1024 * 1024,
                    "cudnn_conv_algo_search": "HEURISTIC",
                }
                return ort.InferenceSession(
                    str(model_path), sess_options=so,
                    providers=[("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"],
                )
            except Exception as e:
                logger.warning("Model %s GPU 加载失败，回退 CPU: %s", label, e)
        return ort.InferenceSession(
            str(model_path), sess_options=so,
            providers=["CPUExecutionProvider"],
        )

    def set_detection_params(self, phone_iou_threshold: Optional[float] = None):
        """设置 Model B 动态 IOU 阈值（INNO-1 反馈回路）。"""
        self._phone_iou_threshold = phone_iou_threshold

    def warmup(self, n: int = 3) -> None:
        """预热推理，避免首帧卡顿。

        假帧 dtype 按 session 实际输入类型构造（fp16 模型喂 float32 会
        抛类型异常并被吞掉——预热静默失效、首帧仍卡顿）；
        Model A 未启用（纯预览）时仍预热 Model B。
        """
        if self._session_a is None and self._session_b is None:
            return
        if self._session_a is not None:
            dummy_a = np.zeros(
                (1, 3, self._input_size_a, self._input_size_a),
                dtype=self._input_dtype("a"))
            try:
                for _ in range(n):
                    self._session_a.run(None, {self._input_name("a"): dummy_a})
            except Exception:
                pass
        if self._session_b is not None:
            dummy_b = np.zeros(
                (1, 3, self._input_size_b, self._input_size_b),
                dtype=self._input_dtype("b"))
            try:
                for _ in range(n):
                    self._session_b.run(None, {self._input_name("b"): dummy_b})
            except Exception:
                pass

    def _input_name(self, model: str) -> str:
        session = self._session_a if model == "a" else self._session_b
        return session.get_inputs()[0].name

    def _input_dtype(self, model: str) -> np.dtype:
        """按 session 实际输入类型返回 dtype（兼容 float32 / float16 输入的 ONNX）。"""
        session = self._session_a if model == "a" else self._session_b
        if session is None:
            return np.float32
        t = session.get_inputs()[0].type
        return np.float16 if "float16" in t else np.float32

    # --------------------------------------------------------
    # 预处理
    # --------------------------------------------------------

    @staticmethod
    def _letterbox(frame: np.ndarray, target_size: int):
        """等比例缩放 + 居中填充，保持宽高比。

        Returns:
            (letterboxed_image, scale, (pad_left, pad_top))
        """
        ih, iw = frame.shape[:2]
        scale = min(target_size / iw, target_size / ih)
        nw = max(int(iw * scale), 1)
        nh = max(int(ih * scale), 1)

        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw = target_size - nw
        dh = target_size - nh
        pad_left = dw // 2
        pad_top = dh // 2

        canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
        canvas[pad_top:pad_top + nh, pad_left:pad_left + nw] = resized
        return canvas, scale, (pad_left, pad_top)

    def _preprocess(self, frame: np.ndarray, model: str = "a") -> np.ndarray:
        """letterbox + BGR→RGB + CHW + 归一化。

        2026-09-30 性能改造（py-spy 实测本函数占 GUI 主线程 ~32%，两模型
        合计 ~35ms/帧）：原实现 cvtColor→astype→/=255 三次全图遍历；现融合
        为**一次 ufunc**——BGR→RGB 用 [..., ::-1] 零拷贝视图，乘 fp16/fp32
        标量在转换 dtype 的同一次遍历里完成归一化。数值上与原链等价
        （fp16 舍入差 ~1e-3 相对量级，对推理无影响，有等价测试锁定）。
        """
        size = self._input_size_a if model == "a" else self._input_size_b
        img, scale, pad = self._letterbox(frame, size)
        if model == "a":
            self._lb_scale_a, self._lb_pad_a = scale, pad
        else:
            self._lb_scale_b, self._lb_pad_b = scale, pad

        dtype = self._input_dtype(model)
        # uint8 视图 × (1/255) 标量 → 目标 dtype 数组：通道反转+归一化+转
        # dtype 单遍完成（NEP50 下 uint8×fp16 标量正确提升为 fp16）
        arr = img[..., ::-1] * dtype(1.0 / 255.0)
        arr = np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))  # HWC -> CHW
        return arr[np.newaxis, ...]

    # --------------------------------------------------------
    # 推理
    # --------------------------------------------------------

    def _safe_infer(self, session, input_data: Dict[str, np.ndarray]):
        """带 GPU OOM 回退的推理。"""
        try:
            return session.run(None, input_data)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or not self._gpu_available:
                raise
            import onnxruntime as ort
            input_name = list(input_data.keys())[0]
            is_a = (input_name == self._input_name("a"))
            if (is_a and self._cpu_fallback_a) or (not is_a and self._cpu_fallback_b):
                raise
            logger.warning("GPU OOM，动态切换 %s 至 CPU 推理", "Model A" if is_a else "Model B")
            path = self.model_a_path if is_a else self.model_b_path
            cpu_session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"])
            if is_a:
                self._session_a, self._cpu_fallback_a = cpu_session, True
            else:
                self._session_b, self._cpu_fallback_b = cpu_session, True
            return cpu_session.run(None, input_data)

    def _infer_a(self, frame: np.ndarray) -> Tuple[DetectionResult, float]:
        """Model A 全图推理。"""
        if self._session_a is None:
            # 模型A未启用（纯预览模式）：返回空结果，不推理
            return (DetectionResult(
                boxes=np.zeros((0, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                class_ids=np.zeros((0,), dtype=np.int64),
                class_names=self.model_a_classes,
            ), 0.0)
        input_tensor = self._preprocess(frame, "a")
        t0 = time.perf_counter()
        raw = self._safe_infer(self._session_a, {self._input_name("a"): input_tensor})
        result = self._parse_yolov8_output(
            raw, self.model_a_classes, self.conf_a, self.iou_a, frame.shape)
        result = self._postprocess_a(result, frame.shape)
        elapsed = (time.perf_counter() - t0) * 1000.0
        result.inference_time_ms = elapsed
        return result, elapsed

    def _infer_b(self, frame: np.ndarray, roi: Optional[tuple] = None) -> DetectionResult:
        """Model B 推理：ROI 模式或全图模式。"""
        if roi is not None:
            x1, y1, x2, y2 = roi
            crop_w, crop_h = x2 - x1, y2 - y1
            if crop_w >= 32 and crop_h >= 32:
                crop = frame[y1:y2, x1:x2]
                input_tensor = self._preprocess(crop, "b")
                raw = self._safe_infer(self._session_b, {self._input_name("b"): input_tensor})
                result = self._parse_yolov8_output(
                    raw, self.model_b_classes, self.conf_b,
                    self._effective_iou_b(), crop.shape)
                # 坐标映射回原图
                if len(result) > 0:
                    result.boxes[:, 0] += x1
                    result.boxes[:, 1] += y1
                    result.boxes[:, 2] += x1
                    result.boxes[:, 3] += y1
                return result
        # ROI 无效 → 回退全图
        input_tensor = self._preprocess(frame, "b")
        raw = self._safe_infer(self._session_b, {self._input_name("b"): input_tensor})
        return self._parse_yolov8_output(
            raw, self.model_b_classes, self.conf_b, self._effective_iou_b(), frame.shape)

    def _effective_iou_b(self) -> float:
        return self._phone_iou_threshold if self._phone_iou_threshold is not None else self.iou_b

    # --------------------------------------------------------
    # 主入口：分层/并行推理
    # --------------------------------------------------------

    def detect_frame(
        self, frame: np.ndarray, run_model_b: bool = True
    ) -> DetectionResult:
        """处理一帧，返回 A+B 合并结果。

        分层模式（默认）：A 全图 → face ROI → B 仅在 ROI 推理。
        非分层模式：A、B 并行全图推理。

        Args:
            frame: BGR 图像 (H, W, 3)
            run_model_b: 本帧是否运行 Model B（节流控制）

        Returns:
            合并后的 DetectionResult（含 face_roi 与 model_b_skipped）
        """
        self._frame_id += 1
        has_b = self._session_b is not None and run_model_b

        if self.hierarchical_enabled or not has_b:
            # 分层或无需 B：串行
            result_a, t_a = self._infer_a(frame)
            result_b = None
            if has_b:
                roi = result_a.face_roi
                hand_roi = self._compute_hand_roi(result_a, frame.shape) if roi is not None else None
                result_b = self._infer_b(frame, hand_roi)
        else:
            # 并行：A、B 同时全图
            input_a = self._preprocess(frame, "a")
            input_b = self._preprocess(frame, "b")
            t0 = time.perf_counter()
            fa = self._executor.submit(
                self._safe_infer, self._session_a, {self._input_name("a"): input_a})
            fb = self._executor.submit(
                self._safe_infer, self._session_b, {self._input_name("b"): input_b})
            raw_a, raw_b = fa.result(), fb.result()
            result_a = self._parse_yolov8_output(
                raw_a, self.model_a_classes, self.conf_a, self.iou_a, frame.shape)
            result_a = self._postprocess_a(result_a, frame.shape)
            result_b = self._parse_yolov8_output(
                raw_b, self.model_b_classes, self.conf_b, self._effective_iou_b(), frame.shape)
            result_a.inference_time_ms = (time.perf_counter() - t0) * 1000.0

        # 合并 A+B
        if result_b is not None and len(result_b) > 0:
            merged = DetectionResult(
                boxes=np.concatenate([result_a.boxes, result_b.boxes], axis=0),
                scores=np.concatenate([result_a.scores, result_b.scores], axis=0),
                class_ids=np.concatenate([result_a.class_ids, result_b.class_ids + len(self.model_a_classes)], axis=0),
                class_names=self.model_a_classes + self.model_b_classes,
                face_roi=result_a.face_roi,
                inference_time_ms=result_a.inference_time_ms,
                model_b_skipped=(self._session_b is not None and not run_model_b),
            )
        else:
            merged = DetectionResult(
                boxes=result_a.boxes, scores=result_a.scores, class_ids=result_a.class_ids,
                class_names=self.model_a_classes + self.model_b_classes,
                face_roi=result_a.face_roi,
                inference_time_ms=result_a.inference_time_ms,
                model_b_skipped=(self._session_b is not None and not run_model_b),
            )
        return merged

    # --------------------------------------------------------
    # YOLOv8 输出解析
    # --------------------------------------------------------

    def _parse_yolov8_output(
        self, raw_output, class_names: List[str],
        conf_threshold: float, iou_threshold: float, original_shape: tuple,
    ) -> DetectionResult:
        """解析 ultralytics YOLO 系列输出张量（v8/v11 共用 (4+nc, N) 布局）。

        函数名沿用 YOLOv8 是历史原因——该输出布局在 v8/v9/v10/v11 间未变，
        现役模型为 YOLO11m 仍走此处；名称已散见于测试与 scripts
        （annotate_dbm_to_65421.py 等），故不重命名。
        """
        if not raw_output or len(raw_output) == 0:
            return DetectionResult(
                boxes=np.empty((0, 4)), scores=np.empty((0,)),
                class_ids=np.empty((0,), dtype=np.int32), class_names=class_names)

        output = raw_output[0]
        if output.ndim == 3 and output.shape[1] > 4:
            output = output[0]
        if output.ndim != 2:
            return DetectionResult(
                boxes=np.empty((0, 4)), scores=np.empty((0,)),
                class_ids=np.empty((0,), dtype=np.int32), class_names=class_names)

        num_classes = len(class_names)
        # 统一为 (4+nc, N) 布局
        if output.shape[0] < 4 + num_classes and output.shape[1] >= 4 + num_classes:
            output = output.T
        if output.shape[0] < 4 + num_classes:
            return DetectionResult(
                boxes=np.empty((0, 4)), scores=np.empty((0,)),
                class_ids=np.empty((0,), dtype=np.int32), class_names=class_names)

        # ⚠️ 2026-09-25 修复：**必须在算术之前把 dtype 升到 float32**。
        # 现役两个模型都是 FP16 ONNX（`*_fp16.onnx`），ORT 直接吐 float16 输出。
        # float16 的上界只有 65504 —— 而框的两轴跨度相乘极易超过它
        # （1080p 下边长 >256px 就爆，实测 2098×1354 帧上 (1355−95)²≈1.6e6）。
        # 后果不是"精度略差"，而是**静默失效**：
        #   1. `_iou`/`_simple_nms` 里 inter/area/union 全变 inf，inf+inf−inf=nan，
        #      而 NaN 参与比较恒为 False → NMS 的抑制分支永不进入 → **NMS 形同虚设**；
        #   2. `_nearest` 的面积键全变 inf → 全部平局 → max 退回比置信度 →
        #      **「就近」判据退化成它本要取代的「最大置信度」**，副驾会被锁成主驾
        #      （已用真实 FP16 数据复现：主驾 600×900 与副驾 400×600 面积同为 inf，
        #       最终选中置信度更高的副驾）。
        # 单测测不出，因为测试夹具构造的是 `dtype=np.float64` 的合成框。
        # 注意：上升只发生在解析边界之后，模型输出本身仍是 FP16 精度
        # （float16 在 1024~2048 区间步长为 1.0，故坐标约有 ±0.5px 量化误差）。
        output = output.astype(np.float32, copy=False)

        bbox = output[:4, :]
        scores = output[4:4 + num_classes, :]

        cx, cy, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        best_cls = np.argmax(scores, axis=0)
        best_conf = np.max(scores, axis=0)
        valid = best_conf > conf_threshold
        if not np.any(valid):
            return DetectionResult(
                boxes=np.empty((0, 4)), scores=np.empty((0,)),
                class_ids=np.empty((0,), dtype=np.int32), class_names=class_names)

        idx = np.where(valid)[0]
        cls_ids = best_cls[idx].astype(np.int32)
        confs = best_conf[idx]

        # 坐标映射回原图（当前输入可能是 crop 或全图）
        orig_h, orig_w = original_shape[:2]
        scale = self._lb_scale_b if len(class_names) == len(self.model_b_classes) else self._lb_scale_a
        pad_x, pad_y = (self._lb_pad_b if len(class_names) == len(self.model_b_classes) else self._lb_pad_a)
        inv = 1.0 / max(scale, 0.001)

        d_x1 = np.maximum(0, (x1[idx] - pad_x) * inv)
        d_y1 = np.maximum(0, (y1[idx] - pad_y) * inv)
        d_x2 = np.minimum(orig_w, (x2[idx] - pad_x) * inv)
        d_y2 = np.minimum(orig_h, (y2[idx] - pad_y) * inv)
        keep = (d_x2 > d_x1) & (d_y2 > d_y1)
        # 非有限坐标防护（2026-09-18）：第三方/旧模型导出可能产出 inf/nan 坐标，
        # 下游 boxes_of()/detections 的 int() 转换会抛 OverflowError（实测旧
        # yolov8m 导出出现过；模型可运行时热切换，故在此统一丢弃）
        keep &= (np.isfinite(d_x1) & np.isfinite(d_y1)
                 & np.isfinite(d_x2) & np.isfinite(d_y2))

        boxes = np.stack([d_x1[keep], d_y1[keep], d_x2[keep], d_y2[keep]], axis=1)
        cls_ids = cls_ids[keep]
        confs = confs[keep]

        # 类别内 NMS（跳过互删的类别按类别名判断——按本地 id 硬编码会跨模型
        # 泄漏：评审 P1-4，Model B 的 cls 1=cigarette 曾精确命中 Model A 的
        # eye_open skip 位，导致香烟重复框全部存活）
        boxes, confs, cls_ids = self._simple_nms(
            boxes, confs, cls_ids, iou_threshold, class_names)

        return DetectionResult(
            boxes=boxes, scores=confs, class_ids=cls_ids, class_names=class_names)

    @staticmethod
    def _simple_nms(boxes: np.ndarray, confs: np.ndarray, cls_ids: np.ndarray,
                    iou_threshold: float,
                    class_names: Optional[List[str]] = None,
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """类别内 NMS。eye_closed/eye_open 同属眼部，不做互删。

        skip 判定按类别名（跨模型安全）：Model A 的 {1,3} 本地 id 硬编码
        会被 Model B 共用——cigarette（B 的 cls 1）曾因此完全不做 NMS。
        """
        if len(boxes) <= 1:
            return boxes, confs, cls_ids

        skip_names = {"eye_closed", "eye_open"}  # 眼部双框并存（左右眼）

        def _name_of(cls_id: int) -> Optional[str]:
            if class_names and 0 <= int(cls_id) < len(class_names):
                return class_names[int(cls_id)]
            return None

        keep_boxes, keep_confs, keep_cls = [], [], []

        for cls_id in np.unique(cls_ids):
            mask = cls_ids == cls_id
            cb, cc = boxes[mask], confs[mask]
            if _name_of(cls_id) in skip_names:
                keep_boxes.append(cb)
                keep_confs.append(cc)
                keep_cls.append(np.full(len(cb), cls_id, dtype=np.int32))
                continue
            order = np.argsort(-cc)
            picked = []
            for i in order:
                if len(picked) == 0:
                    picked.append(i)
                    continue
                iou = DualModelDetector._iou(cb[i], cb[picked])
                if np.max(iou) > iou_threshold:
                    continue
                # 包含合并(IoMin):IoU-NMS 拦不住"大框套小框"的同目标双检
                # (实测:手机+手的大框 vs 手机本体的紧框,IoU≈0.38 双双存活);
                # 同类别两框交集占较小框面积 ≥50% 视为同一目标,留高置信度者
                pi = np.asarray(picked)
                ix1 = np.maximum(cb[i, 0], cb[pi, 0])
                iy1 = np.maximum(cb[i, 1], cb[pi, 1])
                ix2 = np.minimum(cb[i, 2], cb[pi, 2])
                iy2 = np.minimum(cb[i, 3], cb[pi, 3])
                inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
                a_i = (cb[i, 2] - cb[i, 0]) * (cb[i, 3] - cb[i, 1])
                a_p = (cb[pi, 2] - cb[pi, 0]) * (cb[pi, 3] - cb[pi, 1])
                iomin = inter / np.maximum(np.minimum(a_i, a_p), 1e-6)
                if np.max(iomin) < 0.5:
                    picked.append(i)
            picked = np.asarray(picked)
            keep_boxes.append(cb[picked])
            keep_confs.append(cc[picked])
            keep_cls.append(np.full(len(picked), cls_id, dtype=np.int32))

        if keep_boxes:
            return (np.concatenate(keep_boxes), np.concatenate(keep_confs),
                    np.concatenate(keep_cls))
        return boxes, confs, cls_ids

    @staticmethod
    def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """单个 box 与一组 box 的 IoU。"""
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area_box = (box[2] - box[0]) * (box[3] - box[1])
        area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = area_box + area_boxes - inter
        return inter / np.maximum(union, 1e-6)

    # --------------------------------------------------------
    # ROI 计算
    # --------------------------------------------------------

    def _postprocess_a(self, result: DetectionResult,
                       frame_shape: Optional[tuple] = None) -> DetectionResult:
        """Model A 后处理统一出口：多人过滤 + 主脸选择。

        三个 Model A 推理路径（_infer_a / detect_frame 并行分支 / parallel_detect）
        都经由本方法，保证行为一致。frame_shape 供主驾驶侧先验判定使用。
        """
        result = self._dedup_eye_closed(result)
        result = self._filter_primary_operator(result, frame_shape)
        result.face_roi = self._select_largest_face(result)
        return result

    def _dedup_eye_closed(self, result: DetectionResult) -> DetectionResult:
        """眼部同帧去重：帧内存在任一 eye_open 时丢弃全部 eye_closed。

        2026-10-26 实测（低头看手机录屏复盘）：低头时 Model A **异眼共帧**
        输出——一只眼读 open、另一只读 pseudo-closed（框分属两眼、零重叠，
        录屏 94% 的 eye_closed 帧与 eye_open 共帧），伪闭眼进入时序引擎抬高
        PERCLOS/连续闭眼，把「低头看手机」误升级成疲劳 CRITICAL（实机日志
        PERCLOS 0.567 / 连续闭眼 21 帧，行为通道全程无）。真闭眼双眼同闭、
        无 eye_open 共帧（01-03 素材 2369 帧实测共存率 0%），原样保留。

        2026-10-28 加**眨眼宽限**：首版帧级去重实测把真眨眼一并吃掉——眨眼
        时眼框剧变，模型几乎必然在眨眼帧同帧吐出低置信 eye_open 重复框
        （眼类跳过类内 NMS），实机眨眼率 21~37/min → 0.0/min(满窗)、PERCLOS
        恒 0（回归）。眨眼是 1~3 帧瞬态、低头伪闭眼是持续数秒的稳定共帧——
        连续共帧前 grace_frames 帧放行（眨眼照常计数），超时才开始抑制
        （伪闭眼每段只漏前 3 帧，PERCLOS 影响可忽略）。

        ⚠️ _eye_cofire_run 是检测器实例状态：本方法经 _postprocess_a 被
        三条 Model A 路径共用，生产环境同一检测器同一时刻只有一条实时
        流在跑；GUI 基线采集等偶发插入帧会污染计数（最坏：一次眨眼被
        抑制或伪闭眼多漏 3 帧），可接受。
        """
        if not self.eye_dedup_enabled:
            return result
        names = result.class_names

        def _is(i: int, name: str) -> bool:
            cid = int(result.class_ids[i])
            return 0 <= cid < len(names) and names[cid] == name

        # 共帧计数先于一切早退：len<2 / 无 open 的帧要重置计数，
        # 否则单框帧（如仅剩一个眼框）不打破连续共帧序列，宽限语义失真
        has_open = any(_is(i, "eye_open") for i in range(len(result.boxes)))
        has_closed = any(_is(i, "eye_closed") for i in range(len(result.boxes)))
        if has_open and has_closed:
            self._eye_cofire_run += 1
        else:
            self._eye_cofire_run = 0
        if (len(result.boxes) < 2 or not has_open
                or self._eye_cofire_run <= self.eye_dedup_grace_frames):
            return result  # 眨眼瞬态（宽限期内）或无 open 证据帧：原样保留
        keep_b, keep_s, keep_c = [], [], []
        for i in range(len(result.boxes)):
            if _is(i, "eye_closed"):
                continue
            keep_b.append(result.boxes[i])
            keep_s.append(result.scores[i])
            keep_c.append(result.class_ids[i])
        result.boxes = np.stack(keep_b)
        result.scores = np.asarray(keep_s)
        result.class_ids = np.asarray(keep_c, dtype=result.class_ids.dtype)
        return result

    def _filter_primary_operator(
        self, result: DetectionResult, frame_shape: Optional[tuple] = None
    ) -> DetectionResult:
        """多人防误检：锁定主驾驶员，丢弃其他人员的检测。

        分三层过滤（仅作用于 Model A 类别）：
        1. person：只保留置信度最高的主 person（主驾驶员锚点）
        2. face：只保留与主 person 空间关联的人脸（IoU 或中心包含关系）
        3. eye_closed / eye_open / mouth_open：只保留与主 face 关联的框
           （框中心落在主 face 扩展区域内）——防止副驾的眼口状态
           抢走 get_scores() 的最高置信度，污染疲劳判定

        无 person 检出时（特写/半身构图为常态）改用最大面积 face 作锚点
        兜底（评审 P1-7）：原实现直接放行全部框，副驾眼口照样污染判定——
        最需要防误检的构图下过滤完全失效。

        锚点选择链（2026-09-18 加入 driver_side 位置先验）：
        主驾驶侧 person → 主驾驶侧 face → 全体 person → 全体 face。
        仅按置信度锚定时，副驾（更近镜头/光照更好）会顶替主驾。

        Args:
            result: Model A 解析后的 DetectionResult
            frame_shape: 原帧形状 (H, W, C)，用于判定"主驾驶侧"；
                为 None 时位置先验不生效（行为回退到只看置信度）

        Returns:
            过滤后的 DetectionResult；功能关闭时原样返回。
        """
        if not self.multi_person_filter_enabled or len(result) == 0:
            return result

        n = len(result.boxes)
        names = result.class_names
        keep = np.zeros(n, dtype=bool)

        def _cls_name(i: int) -> Optional[str]:
            cid = int(result.class_ids[i])
            if 0 <= cid < len(names):
                return names[cid]
            return None

        # 0) 主驾驶侧先验（2026-09-18 新增）：config `driver_side` = right|left|auto。
        # 用户实测场景：画面右侧为真主驾（条纹衣），左侧为模拟副驾（戴耳机）——
        # 原实现只按"最大置信度 person"锚定，一旦只检出副驾的 person（主驾常因
        # 贴近镜头/半身构图检不出 person），副驾的眼口状态就顶替了主驾参与疲劳判定。
        frame_w = None
        if frame_shape is not None and len(frame_shape) >= 2:
            frame_w = float(frame_shape[1])

        def _on_driver_side(i: int) -> bool:
            """候选框中心是否位于主驾驶侧（auto 或未知画幅时恒 True）。"""
            if frame_w is None or self.mpf_driver_side not in ("left", "right"):
                return True
            cx = (float(result.boxes[i][0]) + float(result.boxes[i][2])) / 2.0
            return cx >= frame_w / 2.0 if self.mpf_driver_side == "right" else cx < frame_w / 2.0

        person_idx = [i for i in range(n) if _cls_name(i) == "person"]
        face_idx = [i for i in range(n) if _cls_name(i) == "face"]
        person_side = [i for i in person_idx if _on_driver_side(i)]
        face_side = [i for i in face_idx if _on_driver_side(i)]

        # 1) 锚点选择：**默认按"离镜头最近"（框面积最大）**——摄像头朝向主驾，
        #    主驾即最近/最大者（实测双人素材 40/40 帧成立，且比"最大置信度"
        #    稳健得多：两人置信度裕度仅约 5%，主驾姿态一变就会翻给副驾）。
        #    该判据不依赖左右，与已有的 _select_largest_face 同准则。
        #    `driver_side` 为**可选**覆盖（right/left），默认 "auto" 不做任何
        #    左右假设；配置后先按侧过滤，再在侧内取最近者。
        #    链：主驾侧 person → 主驾侧 face → 全体 person → 全体 face（兜底防无输出）
        if not person_side:
            if face_side:
                return self._filter_by_face_anchor(result, face_side, keep)
            if not person_idx:
                if not face_idx:
                    return result  # 无 person 也无 face：无可锚定，原样返回
                return self._filter_by_face_anchor(result, face_idx, keep)
            primary = self._nearest(result, person_idx)
        else:
            primary = self._nearest(result, person_side)

        keep[primary] = True
        p_box = result.boxes[primary]

        # 2) face 选择（候选优先级）：与主 person 关联且在主驾驶侧 → 主驾驶侧任意脸
        #    → 与主 person 关联（原行为）。只按"关联"会被宽 person 框骗到——
        #    副驾的脸若落在主驾 person 框内会被误当主驾的脸（诊断实测出现过：
        #    锚点 person 在右侧，face_roi 却落到左侧 44%）。
        associated_any: List[int] = []
        associated_side: List[int] = []
        for i in range(n):
            if _cls_name(i) != "face":
                continue
            fb = result.boxes[i]
            iou = self._iou(fb, p_box[None, :])[0]
            fc = ((fb[0] + fb[2]) / 2.0, (fb[1] + fb[3]) / 2.0)
            inside = p_box[0] <= fc[0] <= p_box[2] and p_box[1] <= fc[1] <= p_box[3]
            if iou > self.mpf_face_iou_threshold or inside:
                associated_any.append(i)
                if _on_driver_side(i):
                    associated_side.append(i)

        #    ⚠️ 2026-09-25 修复回归：`face_side` 这一级**只在显式配置了
        #    driver_side=left|right 时才可用**。auto 下 `_on_driver_side()` 恒真
        #    （见其实现），`face_side` 退化为"画面里所有的脸"——当主驾的脸没被
        #    检出（低头/侧脸/遮挡，README 自述的高频情形）而 `associated_*` 双双
        #    为空时，它会去捡画面中最"近"的那张脸，可能是副驾的。这与 README
        #    「无 face 锚点确认归属时宁可不报，不误用副驾数据」的取舍直接矛盾。
        #    修复后 auto 回落到 `associated_any`（= 原行为：无关联脸则 face_roi
        #    保持 None，不产出眼口判定）。
        side_fallback: List[int] = (
            face_side if self.mpf_driver_side in ("left", "right") else [])
        face_candidates = (associated_side or side_fallback or associated_any)

        # 多个候选脸只保留选中的那一张。原实现把全部关联脸都 keep 了，与其注释
        # "多个关联脸时保留最高者"不符——宽 person 框下会把另一侧人的脸一并留下：
        # 界面上给非主驾也画框，且 face_roi 与眼口过滤可能取到不同的人。
        face_kept: Optional[int] = (
            self._nearest(result, face_candidates) if face_candidates else None)
        if face_kept is not None:
            keep[face_kept] = True

        # 3) 眼口状态：框中心落在主 face 扩展区域内才保留
        if face_kept is not None:
            self._keep_boxes_in_face_region(result, keep, face_kept)

        if keep.all():
            return result

        return DetectionResult(
            boxes=result.boxes[keep],
            scores=result.scores[keep],
            class_ids=result.class_ids[keep],
            class_names=names,
            face_roi=result.face_roi,
            inference_time_ms=result.inference_time_ms,
            model_b_skipped=result.model_b_skipped,
        )

    @staticmethod
    def _nearest(result: DetectionResult, candidates: List[int]) -> int:
        """候选中"离镜头最近"者（框面积最大，平局比置信度）。

        摄像头朝向主驾 → 主驾即画面中最近的 person/face，该判据不依赖左右
        （实测双人素材 40/40 帧成立），且与 `_select_largest_face` 同准则，
        保证过滤锚点与 face_roi 同源。
        """
        def _key(i: int) -> tuple:
            b = result.boxes[i]
            area = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
            return (area, float(result.scores[i]))

        return max(candidates, key=_key)

    def _filter_by_face_anchor(
        self, result: DetectionResult, face_idx: List[int], keep: np.ndarray
    ) -> DetectionResult:
        """无人时的兜底过滤：以最大面积 face 为锚，丢弃其余 face 与无关眼口框。"""
        n = len(result.boxes)
        names = result.class_names

        anchor = self._nearest(result, face_idx)
        keep[anchor] = True
        for i in face_idx:
            if i != anchor:
                keep[i] = False

        self._keep_boxes_in_face_region(result, keep, anchor)

        if keep.all():
            return result
        return DetectionResult(
            boxes=result.boxes[keep],
            scores=result.scores[keep],
            class_ids=result.class_ids[keep],
            class_names=names,
            face_roi=result.face_roi,
            inference_time_ms=result.inference_time_ms,
            model_b_skipped=result.model_b_skipped,
        )

    def _keep_boxes_in_face_region(
        self, result: DetectionResult, keep: np.ndarray, face_idx: int
    ) -> None:
        """眼口状态框中心落在指定 face 扩展区域内才保留（就地更新 keep）。"""
        names = result.class_names
        fx1, fy1, fx2, fy2 = result.boxes[face_idx]
        fw, fh = max(fx2 - fx1, 1.0), max(fy2 - fy1, 1.0)
        exp = self.mpf_roi_expand_ratio
        rx1, ry1 = fx1 - fw * exp, fy1 - fh * exp
        rx2, ry2 = fx2 + fw * exp, fy2 + fh * exp
        for i in range(len(result.boxes)):
            cid = int(result.class_ids[i])
            if not (0 <= cid < len(names)):
                continue
            if names[cid] not in ("eye_closed", "eye_open", "mouth_open"):
                continue
            if keep[i]:
                continue  # 已保留的不动（keep 仅做收紧，不做撤销）
            b = result.boxes[i]
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                keep[i] = True

    @staticmethod
    def _select_largest_face(result: DetectionResult) -> Optional[tuple]:
        """选取面积最大的 face 框。"""
        boxes = result.boxes_of("face")
        if not boxes:
            return None
        largest = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        return largest

    def _compute_hand_roi(self, result_a: DetectionResult,
                          frame_shape: tuple) -> Optional[tuple]:
        """计算手部 ROI：person 框优先，face 几何推算兜底。"""
        h, w = frame_shape[:2]

        # 策略1：person 框上半部分
        person_boxes = result_a.boxes_of("person")
        if person_boxes:
            px1, py1, px2, py2 = person_boxes[0]
            ph = max(py2 - py1, 1)
            x1 = max(0, int(px1))
            y1 = max(0, int(py1 - ph * 0.1))
            x2 = min(w, int(px2))
            y2 = min(h, int(py1 + ph * 0.65))
            if x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)

        # 策略2：face 几何推算
        if result_a.face_roi is not None:
            fx1, fy1, fx2, fy2 = result_a.face_roi
            fw = max(fx2 - fx1, 1)
            fh = max(fy2 - fy1, 1)
            x_expand = fw * self.hand_expand_w
            x1 = max(0, int(fx1 - x_expand))
            y1 = max(0, int(fy2))
            x2 = min(w, int(fx2 + x_expand))
            y2 = min(h, int(fy2 + fh * self.hand_expand_h))
            if x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)

        return None  # 回退全图

    # --------------------------------------------------------
    # Model A 单模型入口（基线采集人脸定位调用：GuiBridge 与
    # BaselineCalibrator.run，OpenCV 5.x 无 Haar 后的替代路径）
    # --------------------------------------------------------

    def detect_a(self, frame: np.ndarray) -> DetectionResult:
        """Model A 全图推理。"""
        result, _ = self._infer_a(frame)
        return result

    def detect_b(self, frame: np.ndarray, roi: Optional[np.ndarray] = None) -> DetectionResult:
        """Model B 推理。roi 为 None 时全图。"""
        if self._session_b is None:
            return DetectionResult(
                boxes=np.empty((0, 4)), scores=np.empty((0,)),
                class_ids=np.empty((0,), dtype=np.int32), class_names=self.model_b_classes)
        return self._infer_b(frame, roi)

    def parallel_detect(self, frame: np.ndarray) -> Tuple[DetectionResult, DetectionResult]:
        """A、B 并行全图推理。"""
        input_a = self._preprocess(frame, "a")
        input_b = self._preprocess(frame, "b")
        fa = self._executor.submit(self._safe_infer, self._session_a, {self._input_name("a"): input_a})
        fb = self._executor.submit(self._safe_infer, self._session_b, {self._input_name("b"): input_b})
        raw_a, raw_b = fa.result(), fb.result()
        result_a = self._parse_yolov8_output(
            raw_a, self.model_a_classes, self.conf_a, self.iou_a, frame.shape)
        result_a = self._postprocess_a(result_a, frame.shape)
        result_b = self._parse_yolov8_output(
            raw_b, self.model_b_classes, self.conf_b, self._effective_iou_b(), frame.shape)
        return result_a, result_b

    # --------------------------------------------------------
    # 属性
    # --------------------------------------------------------

    @property
    def device_type(self) -> str:
        if self._gpu_available and not (self._cpu_fallback_a and self._cpu_fallback_b):
            return "GPU"
        return "CPU"

    @property
    def input_size_a(self) -> int:
        return self._input_size_a

    @property
    def input_size_b(self) -> int:
        return self._input_size_b

    @property
    def has_model_b(self) -> bool:
        return self._session_b is not None
