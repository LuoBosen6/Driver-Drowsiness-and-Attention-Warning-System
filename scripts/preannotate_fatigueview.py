"""FatigueView 数据集预标注流水线（双标注源 + 眼态冲突裁决）。

分工（用户 2026-10-29 拍板）：
  - person  ← 官方 COCO 预训练权重（yolov8m.pt，独立标注源，切断伪标签自证偏差）
  - face / eye_open / eye_closed / mouth_open ← 当前部署 Model A（复用
    src.detector.DualModelDetector，与 10-16 预标注先例同款路径）
  - Model A 自身 person 输出整路丢弃

眼态规则（用户口头需求）：
  1. 每张脸 eye_open 与 eye_closed 不同框共存——按脸裁决，赢家=两类框置信度
     总和更高者，输家整类剔除
  2. 两只眼各保留各自的框，不做跨眼合并（但要类内 NMS 压掉同眼的堆叠重复框——
     Model A 眼类存在同眼多框堆叠，10-26 批次已实测）

其余规则：
  - 孤儿眼（中心不在任何脸内）剔除；mouth_open 孤儿保留（脸漏检时嘴框是真信号）
  - 只处理 rgb_*.mp4；跳过 ir_*（RGB-only 决策）与 .baiduyun.p.downloading 残缺文件
  - 抽帧用 cap.set(POS_FRAMES) 定位 seek（长视频顺序 grab 太慢）
  - 输出 YOLO txt，类别 id 沿用 Model A data.yaml（face0/eye_closed1/mouth_open2/
    eye_open3/person4），官方 person 落 id4

用法（fatigue 环境）：
  python scripts/preannotate_fatigueview.py \
      --src dataset/FatigueView/Train/Awake \
      --dst outputs/preannotated/Train_Awake \
      --official outputs/preannotate_work/yolov8m_coco.onnx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector import DualModelDetector  # noqa: E402

CLS_NAMES = ["face", "eye_closed", "mouth_open", "eye_open", "person"]
PERSON_CLS = 4
VIZ_COLORS = {  # BGR
    "face": (80, 220, 60), "eye_closed": (60, 60, 230), "mouth_open": (40, 160, 250),
    "eye_open": (250, 200, 60), "person": (60, 220, 220),
}


# ---------- 通用 ONNX YOLO 推理（官方权重用；Model A 走 src.detector） ----------

def letterbox(img: np.ndarray, size: int):
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    return out, scale, pad_x, pad_y


class YoloOnnx:
    """极简 YOLO ONNX 推理：letterbox→RGB/255→parse→类内 NMS。

    parse 复刻 src.detector._parse_yolov8_output 的关键纪律：
    输出先 astype(float32) 再做算术（FP16 NMS 静默失效教训）。
    """

    def __init__(self, path: str, nc: int, size: int):
        so = None
        try:
            self.sess = ort.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        except Exception:
            self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.nc, self.size = nc, size

    def infer(self, bgr: np.ndarray, conf_thres: float, iou_thres: float = 0.45):
        lb, scale, pad_x, pad_y = letterbox(bgr, self.size)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = self.sess.run(None, {self.input_name: blob})
        return self._parse(raw, conf_thres, iou_thres, bgr.shape, scale, pad_x, pad_y)

    def _parse(self, raw, conf_thres, iou_thres, orig_shape, scale, pad_x, pad_y):
        out = raw[0]
        if out.ndim == 3:
            out = out[0]
        out = out.astype(np.float32, copy=False)  # FP16 纪律：算术前升 float32
        nc = self.nc
        if out.shape[0] < 4 + nc and out.shape[1] >= 4 + nc:
            out = out.T
        bbox, scores = out[:4], out[4:4 + nc]
        cls_ids = np.argmax(scores, axis=0)
        confs = np.max(scores, axis=0)
        keep = confs > conf_thres
        cls_ids, confs, b4 = cls_ids[keep], confs[keep], bbox[:, keep]
        if len(confs) == 0:
            return []
        # letterbox 坐标 → 原图
        cx, cy, w, h = b4
        x1 = (cx - w / 2 - pad_x) / scale
        y1 = (cy - h / 2 - pad_y) / scale
        x2 = (cx + w / 2 - pad_x) / scale
        y2 = (cy + h / 2 - pad_y) / scale
        oh, ow = orig_shape[:2]
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, ow)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, oh)
        # 类内贪心 NMS
        final = []
        for c in np.unique(cls_ids):
            m = cls_ids == c
            b, s = boxes[m], confs[m]
            order = np.argsort(-s)
            b, s = b[order], s[order]
            alive = np.ones(len(s), dtype=bool)
            for i in range(len(s)):
                if not alive[i]:
                    continue
                xx1 = np.maximum(b[i, 0], b[:, 0]); yy1 = np.maximum(b[i, 1], b[:, 1])
                xx2 = np.minimum(b[i, 2], b[:, 2]); yy2 = np.minimum(b[i, 3], b[:, 3])
                inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
                a1 = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1])
                a2 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                iou = inter / np.maximum(a1 + a2 - inter, 1e-9)
                alive &= ~((iou > iou_thres) & (np.arange(len(s)) != i))
            for i in np.where(alive)[0]:
                final.append((int(c), float(s[i]), b[i]))
        return final


# ---------- 眼态裁决与合并 ----------

def nms_per_class(dets, iou_thres: float = 0.45):
    """类内贪心 NMS。Model A 检测器对眼类跳过类内 NMS（10-26 实测同眼堆叠
    5~7 框），标注侧必须补齐；两眼框互不重叠，NMS 不会跨眼合并。"""
    if not dets:
        return dets
    out = []
    for c in {d[0] for d in dets}:
        group = [d for d in dets if d[0] == c]
        group.sort(key=lambda d: -d[1])
        alive = [True] * len(group)
        for i in range(len(group)):
            if not alive[i]:
                continue
            bi = group[i][2]
            for j in range(i + 1, len(group)):
                if not alive[j]:
                    continue
                bj = group[j][2]
                xx1, yy1 = max(bi[0], bj[0]), max(bi[1], bj[1])
                xx2, yy2 = min(bi[2], bj[2]), min(bi[3], bj[3])
                inter = max(xx2 - xx1, 0) * max(yy2 - yy1, 0)
                a1 = (bi[2] - bi[0]) * (bi[3] - bi[1])
                a2 = (bj[2] - bj[0]) * (bj[3] - bj[1])
                if inter / max(a1 + a2 - inter, 1e-9) > iou_thres:
                    alive[j] = False
        out.extend(group[i] for i in range(len(group)) if alive[i])
    return out


def merge_labels(model_a_dets, person_dets):
    """按拍板规则合并两个标注源，返回 ((cls_id, conf, box) 列表, 眼态冲突裁决数)。"""
    out = []
    conflicts = 0
    faces = [(c, s, b) for c, s, b in model_a_dets if c == 0]
    eyes_o = [(s, b) for c, s, b in model_a_dets if c == 3]
    eyes_c = [(s, b) for c, s, b in model_a_dets if c == 1]
    mouths = [(c, s, b) for c, s, b in model_a_dets if c == 2]

    def eye_in_face(b, fb):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        return fb[0] <= cx <= fb[2] and fb[1] <= cy <= fb[3]

    # 逐脸眼态裁决：赢家=置信度和更高的状态，输家整类剔除
    for _, _, fb in faces:
        so = [(s, b) for s, b in eyes_o if eye_in_face(b, fb)]
        sc = [(s, b) for s, b in eyes_c if eye_in_face(b, fb)]
        if so and sc:
            conflicts += 1
            keep, cls_id = (so, 3) if sum(s for s, _ in so) >= sum(s for s, _ in sc) else (sc, 1)
        elif so:
            keep, cls_id = so, 3
        elif sc:
            keep, cls_id = sc, 1
        else:
            continue
        for s, b in keep:
            out.append((cls_id, s, b))

    out += faces + mouths  # 脸与嘴原样保留
    out += [(PERSON_CLS, s, b) for c, s, b in person_dets if c == 0]
    return out, conflicts


def draw_viz(img, labels):
    vis = img.copy()
    lw = max(1, round(0.002 * max(vis.shape[:2])))
    for c, s, b in labels:
        x1, y1, x2, y2 = (int(v) for v in b)
        color = VIZ_COLORS[CLS_NAMES[c]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, lw)
        cv2.putText(vis, f"{CLS_NAMES[c]} {s:.2f}", (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return vis


# ---------- 主流程 ----------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="数据源目录（含 id_* 子目录）")
    ap.add_argument("--dst", required=True, help="输出目录（images/labels/viz）")
    ap.add_argument("--model-a-onnx", default=str(ROOT / "models/Model_A/yolo11m_fatigue_fp16.onnx"))
    ap.add_argument("--official-onnx", required=True, help="官方 COCO 权重导出的 ONNX")
    ap.add_argument("--front-step", type=float, default=10.0, help="rgb_front 抽帧步长（秒）")
    ap.add_argument("--other-step", type=float, default=30.0, help="其余视角抽帧步长（秒）")
    ap.add_argument("--a-conf", type=float, default=0.25)
    ap.add_argument("--p-conf", type=float, default=0.40, help="官方 person 置信度阈值")
    ap.add_argument("--viz-every", type=int, default=10)
    ap.add_argument("--ids", default="", help="逗号分隔的 id 白名单（如 id_0071,id_0072），空=全部；"
                                               "增量标注时必填，防止覆盖已人审的旧输出")
    ap.add_argument("--skip-annotated", action="store_true",
                    help="视频级增量：跳过 dst 中已有输出的视频（保护已人审标签不被覆盖）")
    args = ap.parse_args()
    only_ids = {s.strip() for s in args.ids.split(",") if s.strip()}

    src, dst = Path(args.src), Path(args.dst)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(exist_ok=True)
    (dst / "viz").mkdir(exist_ok=True)

    print("加载 Model A（复用线上检测器路径）…")
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    det = DualModelDetector(config)
    det.model_b_path = Path("__skip_model_b__")
    if not det.load_models():
        raise SystemExit("Model A 加载失败")

    print(f"加载官方 COCO 权重 ONNX：{args.official_onnx}")
    official = YoloOnnx(args.official_onnx, nc=80, size=640)

    stats = {"frames": 0, "labels": 0, "eye_conflicts": 0, "orphan_eyes": 0}
    skipped = []
    for idir in sorted(p for p in src.iterdir() if p.is_dir()):
        if only_ids and idir.name not in only_ids:
            continue
        for vpath in sorted(idir.glob("*.mp4")):
            name = vpath.name
            if name.startswith("ir_"):
                skipped.append(f"{idir.name}/{name}（IR 跳过）")
                continue
            if ".downloading" in name:
                skipped.append(f"{idir.name}/{name}（残缺文件跳过）")
                continue
            if args.skip_annotated and any((dst / "images").glob(f"{idir.name}_{vpath.stem}_[0-9]*")):
                # 帧号后缀必须是纯数字：否则 rgb_left 的 glob 会误吞 rgb_left_up 的输出
                skipped.append(f"{idir.name}/{name}（已有标注，增量跳过）")
                continue
            cap = cv2.VideoCapture(str(vpath))
            n_frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
            if n_frames <= 0 or fps <= 0:
                skipped.append(f"{idir.name}/{name}（无法读取）")
                cap.release()
                continue
            step = args.front_step if "front" in name else args.other_step
            stem = f"{idir.name}_{Path(name).stem}"
            nf = 0
            t = 0.0
            while t < n_frames / fps:
                seek = int(t * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, seek)
                ok, frame = cap.read()
                if not ok or frame is None:
                    t += step
                    continue
                a_dets = det.detect_a(frame)
                model_a = list(zip(a_dets.class_ids.astype(int), a_dets.scores, a_dets.boxes))
                model_a = [(c, s, b) for c, s, b in model_a if c != PERSON_CLS]
                model_a = nms_per_class(model_a)  # 眼类堆叠框压制（跨眼不合并）
                p_dets = official.infer(frame, conf_thres=args.p_conf)
                labels, n_conflict = merge_labels(model_a, p_dets)
                stats["eye_conflicts"] += n_conflict
                nf += 1
                stats["frames"] += 1
                stats["labels"] += len(labels)
                fname = f"{stem}_{seek:07d}"  # 文件名用实际 seek 帧号（修复先加步长再命名的偏移）
                t += step
                cv2.imwrite(str(dst / "images" / f"{fname}.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                with open(dst / "labels" / f"{fname}.txt", "w", encoding="utf-8") as f:
                    oh, ow = frame.shape[:2]
                    for c, s, b in labels:
                        cx = (b[0] + b[2]) / 2 / ow; cy = (b[1] + b[3]) / 2 / oh
                        w = (b[2] - b[0]) / ow; h = (b[3] - b[1]) / oh
                        f.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                if stats["frames"] % args.viz_every == 0:
                    cv2.imwrite(str(dst / "viz" / f"{fname}.jpg"), draw_viz(frame, labels))
            cap.release()
            print(f"  {idir.name}/{name}: {nf} 帧")

    print("\n==== 完成 ====")
    print(f"帧 {stats['frames']}，标签 {stats['labels']}（均值 {stats['labels'] / max(stats['frames'], 1):.2f}/帧），眼态冲突裁决 {stats['eye_conflicts']} 次")
    print("跳过：")
    for s in skipped:
        print(f"  {s}")
    print(f"输出：{dst}/images + labels（YOLO）+ viz（每 {args.viz_every} 帧一张供人审）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
