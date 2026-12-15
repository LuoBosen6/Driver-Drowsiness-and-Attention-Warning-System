"""按训练尺寸自动导出 .pt → ONNX(FP32+FP16)，无需手工指定 imgsz。

从 checkpoint 的 train_args 读取训练时的 imgsz，按该尺寸导出
（训练/推理尺寸一致，避免 640 训 960 跑的尺度失配），再走与
convert_fp16.py 相同的 FP16 混合精度转换（Resize 保持 FP32）。

用法:
    python scripts/export_auto_imgsz.py <in.pt> [in2.pt ...] [--outdir models/Model_A]

输出: <outdir>/<基础名>.onnx + <outdir>/<基础名>_fp16.onnx
      基础名 = pt 文件名去 ma_ 前缀，如 ma_yolov8n.pt → yolov8n_fatigue.onnx
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def train_imgsz(pt_path: Path, default: int = 640) -> int:
    """从 checkpoint 读取训练时的 imgsz；读不到时用 default 并告警。"""
    import torch
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    ta = ckpt.get("train_args", {}) or {}
    imgsz = ta.get("imgsz") if isinstance(ta, dict) else getattr(ta, "imgsz", None)
    if isinstance(imgsz, (list, tuple)):
        imgsz = imgsz[0]
    if not imgsz:
        print(f"⚠ {pt_path.name} 未记录训练 imgsz，按 {default} 导出")
        return default
    return int(imgsz)


def fp16_convert(src: Path, dst: Path) -> None:
    """FP32 ONNX → FP16 混合精度（Resize 保持 FP32），与 convert_fp16.py 同配方。"""
    import onnx
    from onnxconverter_common import float16
    model = onnx.load(str(src))
    resize_nodes = [n.name for n in model.graph.node if n.op_type == "Resize"]
    fp16 = float16.convert_float_to_float16(
        model, keep_io_types=True, disable_shape_infer=True,
        node_block_list=resize_nodes,
    )
    onnx.save(fp16, str(dst))
    saved = onnx.load(str(dst))          # 清空过期中间 value_info，
    del saved.graph.value_info[:]        # 否则 ORT 因类型不一致拒载
    onnx.save(saved, str(dst))


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    outdir = Path(ROOT / "models/Model_A")
    if "--outdir" in sys.argv:
        outdir = Path(sys.argv[sys.argv.index("--outdir") + 1])
    outdir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    import onnx

    for pt in args:
        src = Path(pt)
        base = src.stem.replace("ma_", "", 1) if src.stem.startswith("ma_") else src.stem
        if not base.endswith("_fatigue"):
            base += "_fatigue"
        fp32_p, fp16_p = outdir / f"{base}.onnx", outdir / f"{base}_fp16.onnx"
        t0 = time.time()
        sz = train_imgsz(src)
        YOLO(str(src)).export(format="onnx", imgsz=sz, opset=12,
                              dynamic=False, simplify=True, device="cpu")
        os.replace(src.with_suffix(".onnx"), fp32_p)
        shape = onnx.load(str(fp32_p)).graph.input[0].type.tensor_type.shape.dim
        dims = [d.dim_value for d in shape]
        fp16_convert(fp32_p, fp16_p)
        print(f"{base}: 训练imgsz={sz} 导出输入{dims} | "
              f"FP32 {fp32_p.stat().st_size/1e6:.0f}MB → FP16 {fp16_p.stat().st_size/1e6:.0f}MB "
              f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
