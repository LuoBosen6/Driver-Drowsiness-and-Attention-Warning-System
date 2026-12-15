"""枚举摄像头设备 0/1：各抓 5 帧保存样图 + 亮度统计，判定哪个是真实摄像头。"""
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

for dev_id in (0, 1):
    cap = cv2.VideoCapture(dev_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"设备 {dev_id}: 无法打开")
        continue
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH); h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    # 丢弃前几帧（曝光稳定）
    frame = None
    for _ in range(5):
        ret, frame = cap.read()
        time.sleep(0.1)
    ret, frame = cap.read()
    if not ret or frame is None:
        print(f"设备 {dev_id} ({w:.0f}x{h:.0f}): read 失败")
        cap.release()
        continue
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bright = float(np.mean(gray))
    std = float(np.std(gray))
    path = OUT / f"diag_device{dev_id}.jpg"
    from src.platform_utils import safe_imwrite
    safe_imwrite(path, frame)
    print(f"设备 {dev_id} ({w:.0f}x{h:.0f}): 亮度均值={bright:.1f} 方差={std:.1f} "
          f"{'⚠ 全黑/纯色' if std < 5 else 'OK'} → {path}")
    cap.release()
print("\n判读：方差<5 = 黑屏/虚拟设备；方差高且有画面 = 真实摄像头。")
print("请打开 outputs/ 下两张图对比，告诉我哪个设备能看到你。")
