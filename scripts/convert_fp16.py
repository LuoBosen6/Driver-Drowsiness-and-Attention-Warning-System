"""FP16 模型转换：FP32 ONNX → FP16（keep_io_types，Python 侧无需改动）。"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import onnx
from onnxconverter_common import float16

PAIRS = [
    ("models/yolov8m_fatigue.onnx", "models/yolov8m_fatigue_fp16.onnx"),
    ("models/yolov8m_behavior_p2.onnx", "models/yolov8m_behavior_p2_fp16.onnx"),
]

for src, dst in PAIRS:
    src_p, dst_p = ROOT / src, ROOT / dst
    t0 = time.time()
    model = onnx.load(str(src_p))
    # Resize（上采样）保持 FP32：FP16 转换后该节点输出类型与下游期望
    # 不一致导致 onnxruntime 拒载（YOLOv8 导出图 + onnxconverter 1.16
    # op_block_list 的 cast 输出名冲突，按节点名 block 可绕开）；
    # 上采样对精度不敏感，混合精度无损失
    resize_nodes = [n.name for n in model.graph.node if n.op_type == "Resize"]
    fp16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=True,
        node_block_list=resize_nodes,
    )
    onnx.save(fp16, str(dst_p))
    # 清空过期中间 value_info：转换器对 block 节点插入 cast 后类型声明
    # 未同步，onnxruntime 加载时会因 float/float16 不匹配拒载；
    # 清空后 ORT 自行推断中间类型（实测加载正常）
    saved = onnx.load(str(dst_p))
    del saved.graph.value_info[:]
    onnx.save(saved, str(dst_p))
    sz_src, sz_dst = src_p.stat().st_size / 1e6, dst_p.stat().st_size / 1e6
    print(f"{src_p.name}: {sz_src:.0f}MB -> {dst_p.name}: {sz_dst:.0f}MB "
          f"({time.time()-t0:.1f}s, block Resize x{len(resize_nodes)})")
print("done")
