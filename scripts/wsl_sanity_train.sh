#!/usr/bin/env bash
# 端到端训练环境 sanity check：20 张图 + 随机初始化 yolov8n + 2 epoch（不依赖 yolov8m.pt）
# 可用环境变量覆盖：FATIGUE_BASE（默认 ~/fatigue）、FATIGUE_SANITY_DATASET、FATIGUE_PYTHON
set -e
BASE="${FATIGUE_BASE:-$HOME/fatigue}"
SANITY="$BASE/sanity"
src="${FATIGUE_SANITY_DATASET:-$BASE/dataset/model_a_train_v2}"
PY="${FATIGUE_PYTHON:-$BASE/venv/bin/python}"

mkdir -p "$SANITY/images/train" "$SANITY/labels/train" "$SANITY/images/val" "$SANITY/labels/val"

i=0
for f in "$src"/images/train/*.jpg; do
  i=$((i+1)); [ "$i" -gt 20 ] && break
  base=$(basename "$f" .jpg)
  ln -sf "$f" "$SANITY/images/train/$base.jpg"
  ln -sf "$src/labels/train/$base.txt" "$SANITY/labels/train/$base.txt" 2>/dev/null || true
done

j=0
for f in "$src"/images/val/*.jpg; do
  j=$((j+1)); [ "$j" -gt 8 ] && break
  base=$(basename "$f" .jpg)
  ln -sf "$f" "$SANITY/images/val/$base.jpg"
  ln -sf "$src/labels/val/$base.txt" "$SANITY/labels/val/$base.txt" 2>/dev/null || true
done

cat > "$SANITY/data.yaml" <<EOF
path: $SANITY
train: images/train
val: images/val
nc: 5
names: ["face", "eye_closed", "mouth_open", "eye_open", "person"]
EOF

echo "=== sanity 数据就绪: train $i / val $j ==="

cd "$BASE"
export SANITY_ROOT="$SANITY" RUNS_ROOT="$BASE/runs"
"$PY" << "PYEOF"
import os
from ultralytics import YOLO

model = YOLO("yolov8n.yaml")  # 从结构定义随机初始化，不需要预训练权重
results = model.train(
    data=os.path.join(os.environ["SANITY_ROOT"], "data.yaml"),
    epochs=2, imgsz=960, batch=4, device=0, workers=2,
    project=os.environ["RUNS_ROOT"], name="sanity", exist_ok=True,
    verbose=True,
)
print("=== SANITY TRAIN PASSED ===")
print("结果目录:", results.save_dir)
PYEOF
