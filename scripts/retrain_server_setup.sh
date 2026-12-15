#!/usr/bin/env bash
# 模型 A 重训·服务器数据就位与自检（2026-10-29）
# 用法：bash retrain_server_setup.sh   （在 tar 与脚本已 scp 到 /workspace 后运行）
# 产出：/workspace/model_A（数据集）+ 自检报告；全绿才能开训
set -uo pipefail

WS=/workspace
DS=$WS/model_A
EXPECT_TRAIN=8557; EXPECT_VAL=914; EXPECT_TEST=857
# 本地 scripts/retrain_prep_build_list.py 实测的排除后逐类框数
EXPECT_BOXES=(8232 4480 2787 9686 8966)  # face/eye_closed/mouth_open/eye_open/person
EXPECT_TOTAL=34151; EXPECT_VAL_BOXES=3357; EXPECT_TEST_BOXES=3237
NAMES=(face eye_closed mouth_open eye_open person)

echo "== 1. 清理上次损坏的 zip =="
if [ -f "$WS/model_A.zip" ]; then mv -f "$WS/model_A.zip" "$WS/model_A.zip.broken"; echo "已改名为 model_A.zip.broken（保留不删）"; fi

echo "== 2. 解压数据集 =="
mkdir -p "$DS"
tar -xpf "$WS/retrain_dataset.tar" -C "$DS"
echo "解压完成"

echo "== 3. 生成绝对路径清单并更新 data.yaml =="
sed "s|^|$DS/|" "$DS/train_include.txt" > "$DS/train_include_abs.txt"
sed -i "s|^train: .*|train: train_include_abs.txt|" "$DS/data.yaml"
grep -E "^(path|train|val|test):" "$DS/data.yaml"

echo "== 4. 数据自检 =="
FAIL=0
python3 - "$DS" "$EXPECT_TRAIN" "$EXPECT_VAL" "$EXPECT_TEST" "${EXPECT_BOXES[@]}" "$EXPECT_TOTAL" "$EXPECT_VAL_BOXES" "$EXPECT_TEST_BOXES" <<'EOF'
import sys
from pathlib import Path
ds = Path(sys.argv[1])
et, ev, ete = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
eb = [int(x) for x in sys.argv[5:10]]
etot, evb, eteb = int(sys.argv[10]), int(sys.argv[11]), int(sys.argv[12])
fail = 0

def imgs(d):
    return [p for p in (ds / "images" / d).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]

for split, exp in (("train", None), ("val", ev), ("test", ete)):
    n_img = len(imgs(split))
    lbls = [ds / "labels" / split / (p.stem + ".txt") for p in imgs(split)]
    n_lbl = sum(1 for l in lbls if l.exists())
    print(f"[{split}] 图 {n_img} 标 {n_lbl}" + (f"（预期 {exp}）" if exp else "（=清单行数校验）"))
    if n_img != n_lbl:
        print(f"  ✗ {split} 图标签不配对"); fail = 1

# train 清单行数
inc = [l.strip() for l in (ds / "train_include.txt").read_text().splitlines() if l.strip()]
print(f"[train 清单] {len(inc)} 行（预期 {et}）" + ("" if len(inc) == et else "  ✗ 不符") )
fail |= (len(inc) != et)
# 清单文件实际存在
miss = sum(1 for l in inc if not (ds / l).exists())
print(f"[train 清单缺失文件] {miss}" + ("" if miss == 0 else "  ✗"))
fail |= (miss != 0)

# 逐类框数
def boxes(split, only_inc=None):
    from collections import Counter
    c = Counter()
    files = sorted((ds / "labels" / split).glob("*.txt"))
    if only_inc is not None:
        inc_stems = {Path(l).stem for l in inc}
        files = [f for f in files if f.stem in inc_stems]
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                c[int(line.split()[0])] += 1
    return c

ct = boxes("train", only_inc=True)
total = sum(ct.values())
for i, n in enumerate(["face", "eye_closed", "mouth_open", "eye_open", "person"]):
    ok = ct.get(i, 0) == eb[i]
    print(f"[train 框] {n} {ct.get(i, 0)}（预期 {eb[i]}）" + ("" if ok else "  ✗"))
    fail |= (not ok)
print(f"[train 框] 合计 {total}（预期 {etot}）" + ("" if total == etot else "  ✗"))
fail |= (total != etot)

for split, exp in (("val", evb), ("test", eteb)):
    c = boxes(split); t = sum(c.values())
    print(f"[{split} 框] 合计 {t}（预期 {exp}）" + ("" if t == exp else "  ✗"))
    fail |= (t != exp)

sys.exit(1 if fail else 0)
EOF
[ $? -ne 0 ] && FAIL=1

echo "== 5. 环境核验 =="
python3 - <<'EOF'
import torch, ultralytics
print(f"torch {torch.__version__} cuda可用={torch.cuda.is_available()} / ultralytics {ultralytics.__version__}")
assert torch.cuda.is_available(), "CUDA 不可用，禁止开训"
EOF
[ $? -ne 0 ] && FAIL=1

echo "== 6. 结论 =="
if [ "$FAIL" -eq 0 ]; then echo "ALL GREEN —— 可以开训：nohup python3 $WS/train_model_a_retrain.py --data $DS/data.yaml --init $WS/pretrain/best.pt > $WS/train_v2.log 2>&1 &"
else echo "NOT GREEN —— 存在失败项，禁止开训，逐项排查"; fi
