"""贴耳打电话帧的几何量核实（只读诊断，不改任何判定）：
用生产双模型跑 ppt_build/frames/L2_phone_call_alarm.jpg，输出 phone 框与 face 框的
IoU / 中心距比 / 透视宽比三项特征与当前阈值对照，并给出 GeometryVerifier 判定。
用法（WSL）: ~/miniconda3/envs/fatigue/bin/python scripts/diag_ear_call_geometry.py
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from src.config import load_config  # noqa: E402
from src.detector import DualModelDetector  # noqa: E402
from src.geometry_verifier import GeometryConfig, GeometryVerifier  # noqa: E402

IMG = ROOT / "ppt_build" / "frames" / "L2_phone_call_alarm.jpg"


def main():
    cfg = load_config(ROOT / "config.yaml")
    det = DualModelDetector(cfg)
    if not det.load_models():
        print("[ERROR] 模型加载失败")
        return 1
    img = cv2.imread(str(IMG))
    res = det.detect_frame(img)
    face = res.face_roi
    print("frame shape:", img.shape)
    for i in range(len(res.boxes)):
        print("  box:", res.class_names[int(res.class_ids[i])],
              f"{float(res.scores[i]):.3f}", [round(float(v), 1) for v in res.boxes[i]])
    print("face_roi:", None if face is None else [round(float(v), 1) for v in face])
    if face is None:
        print("无人脸框，几何验证无法成立")
        return 0

    fh = float(face[3] - face[1])
    fw = float(face[2] - face[0])
    fc = ((face[0] + face[2]) / 2.0, (face[1] + face[3]) / 2.0)
    gv_cfg = GeometryConfig.from_config(cfg)
    print(f"阈值: iou>{gv_cfg.iou_near_face_threshold} 或 dist_ratio<{gv_cfg.center_dist_face_ratio}"
          f" → 贴脸；透视门 宽>{gv_cfg.perspective_width_ratio}×脸宽 拒绝")

    for i in range(len(res.boxes)):
        name = res.class_names[int(res.class_ids[i])]
        if name not in ("phone", "cigarette"):
            continue
        b = res.boxes[i]
        c = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        dist_ratio = math.hypot(c[0] - fc[0], c[1] - fc[1]) / max(fh, 1e-6)
        inter = _iou_area(b, face)
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        area_f = fw * fh
        iou_v = inter / (area_b + area_f - inter) if (area_b + area_f - inter) > 0 else 0.0
        width_ratio = (b[2] - b[0]) / max(fw, 1e-6)
        print(f"{name}: IoU={iou_v:.3f}（需>0.05）  dist_ratio={dist_ratio:.3f}（需<1.2）"
              f"  宽比={width_ratio:.3f}（透视门>1.4 拒）")

    gv = GeometryVerifier(gv_cfg)
    flags = gv.verify(res, img.shape, frame_step=1, fps=10.0)
    print("单帧判定 verdicts:", gv._last_verdicts)
    print("使用信号 flags:", flags)
    return 0


def _iou_area(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


if __name__ == "__main__":
    sys.exit(main())
