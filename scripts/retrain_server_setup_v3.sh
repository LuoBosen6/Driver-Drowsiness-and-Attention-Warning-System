#!/usr/bin/env bash
# 模型 A 重训 v3·服务器一键收尾（2026-10-30）
# 幂等：环境装好则跳装、A 训完自动接 B、断线重跑本脚本可续。
# 用法（zip 已上传 /workspace 后）：bash /workspace/retrain_server_setup_v3.sh
set -uo pipefail
# 数据工作区默认 /workspace，可用 FATIGUE_WS 覆盖；数据包默认位于工作区同级目录，可用 FATIGUE_DATA_ZIP 覆盖
WS="${FATIGUE_WS:-/workspace}"; DS="$WS/model_A"
ZIP="${FATIGUE_DATA_ZIP:-$(dirname "$WS")/modelA_retrain_v3.zip}"
EXPECT_TRAIN=13086; EXPECT_VAL=914; EXPECT_TEST=857
EXPECT_BOXES=(12772 4864 2796 18303 13784)  # face/eye_closed/mouth_open/eye_open/person
EXPECT_TOTAL=52519; EXPECT_VAL_BOXES=3357; EXPECT_TEST_BOXES=3237
LOG=$WS/go_v3_$(date +%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

echo "== [1/5] 环境安装（清华镜像，torch 钉 cu126 兼容一切现代驱动） =="
if python3 -c "import torch, ultralytics, cv2" 2>/dev/null; then
    echo "环境已就绪，跳过"
else
    pkill -f 'pip3 inst[a]ll' 2>/dev/null; sleep 2
    apt-get install -y -qq libgl1 libglib2.0-0 > /dev/null 2>&1 || apt-get install -y libgl1 libglib2.0-0
    nohup pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60 --retries 5 \
        "torch==2.7.1" "torchvision==0.22.1" "ultralytics==8.4.174" > $WS/env_v3.log 2>&1 &
    P=$!
    echo "pip PID=$P 等待中…"
    for i in $(seq 1 90); do
        sleep 10
        grep -q "Successfully installed" $WS/env_v3.log && break
        kill -0 $P 2>/dev/null || break
    done
    python3 -c "import torch, ultralytics, cv2; assert torch.cuda.is_available()" \
        && echo "torch CUDA OK" || { echo "环境不可用，重跑本脚本续传"; exit 1; }
fi

echo "== [2/5] 解压与就位 =="
if [ ! -f "$DS/.setup_verified_v3" ]; then
    mkdir -p "$DS"
    python3 -c "import zipfile; zipfile.ZipFile('$ZIP').extractall('$DS')"
    sed "s|^|$DS/|" "$DS/train_include.txt" > "$DS/train_include_abs.txt"
    sed -i "s|^train: .*|train: train_include_abs.txt|" "$DS/data.yaml"
    mkdir -p "$WS/pretrain"
    mv -f "$DS/yolo11m.pt" "$WS/pretrain/yolo11m.pt"
else
    echo "数据已就位，跳过解压"
fi

echo "== [3/5] 数据自检 =="
python3 - "$DS" <<'EOF'
import sys
from pathlib import Path
from collections import Counter
ds = Path(sys.argv[1])
fail = 0
inc = [l.strip() for l in (ds/"train_include.txt").read_text().splitlines() if l.strip()]
print(f"[train 清单] {len(inc)} 行（预期 13086）" + ("" if len(inc)==13086 else " ✗"))
fail |= (len(inc) != 13086)
miss = sum(1 for l in inc if not (ds/l).exists())
print(f"[清单缺失] {miss}" + ("" if miss==0 else " ✗")); fail |= (miss != 0)
for split, exp in (("val", 914), ("test", 857)):
    n = len([p for p in (ds/f"images/{split}").iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")])
    print(f"[{split}] {n}（预期 {exp}）" + ("" if n==exp else " ✗")); fail |= (n != exp)
c = Counter()
for l in inc:
    lp = (ds / l.replace("images/", "labels/")).with_suffix(".txt")
    for line in lp.read_text().splitlines():
        if line.strip(): c[int(line.split()[0])] += 1
exp_boxes = {0:12772, 1:4864, 2:2796, 3:18303, 4:13784}
for k, v in exp_boxes.items():
    ok = c.get(k,0)==v
    print(f"[train 框] 类{k} {c.get(k,0)}（预期 {v}）" + ("" if ok else " ✗")); fail |= (not ok)
tot = sum(c.values())
print(f"[train 框] 合计 {tot}（预期 52519）" + ("" if tot==52519 else " ✗")); fail |= (tot != 52519)
sys.exit(1 if fail else 0)
EOF
[ $? -ne 0 ] && { echo "NOT GREEN —— 数据自检失败，禁止开训"; exit 1; }
touch "$DS/.setup_verified_v3"
echo "数据自检 ALL GREEN"

echo "== [4/5] 训练 A → B 串行 =="
if [ ! -f "$DS/.train_a_done" ]; then
    nohup bash -c "python3 $WS/train_model_a_v3.py --version a --data $DS/data.yaml --pretrain $WS/pretrain/yolo11m.pt > $WS/train_v3a.log 2>&1 && touch $DS/.train_a_done && python3 $WS/train_model_a_v3.py --version b --data $DS/data.yaml --pretrain $WS/pretrain/yolo11m.pt > $WS/train_v3b.log 2>&1 && touch $DS/.train_b_done" \
        > /dev/null 2>&1 &
    echo "A→B 串行链已启动（A 日志 $WS/train_v3a.log，B 日志 $WS/train_v3b.log）"
else
    echo "A 已完成标记存在"
fi
sleep 10
pgrep -f "train_model_a_v[3]" >/dev/null && echo "[训练进程确认存活]" || { echo "⚠ 训练进程未出现："; tail -5 $WS/train_v3a.log 2>/dev/null; }

echo "== [5/5] 完成 =="
echo "进度查看：tail $WS/train_v3a.log（A）/ $WS/train_v3b.log（B）；RESULT 行即最终验收数字。"
