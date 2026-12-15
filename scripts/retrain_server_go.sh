#!/usr/bin/env bash
# 模型 A 重训·服务器一键收尾（2026-10-29）
# 背景：入口代理不稳定，本脚本把「切镜像装环境→数据自检→开训」合并为一次连接执行。
# 用法（本机执行）：
#   sshpass -e ssh -p <端口> root@<入口> "bash /workspace/retrain_server_go.sh"
# 脚本内部全程幂等：已完成的步骤自动跳过。
set -uo pipefail
WS=/workspace; DS=$WS/model_A
LOG=$WS/go_$(date +%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

echo "== [1/4] 环境安装（清华镜像，幂等） =="
if python3 -c "import torch, ultralytics" 2>/dev/null; then
    echo "torch/ultralytics 已就绪，跳过安装"
else
    pkill -f 'pip3 inst[a]ll' 2>/dev/null; sleep 2
    # 前台跑（ssh 断了会导致安装中断，所以用 nohup + 等待循环，断线后重跑本脚本可续）
    nohup pip3 install -i https://pypi.tuna.tsinghua.edu.cn/simple \
        --timeout 30 --retries 5 ultralytics==8.4.174 > $WS/env_install_tuna.log 2>&1 &
    PIP_PID=$!
    echo "pip PID=$PIP_PID，等待完成（tuna 镜像 ~10MB/s，torch 554MB 约 1~2 分钟）..."
    for i in $(seq 1 60); do
        sleep 10
        grep -q "Successfully installed" $WS/env_install_tuna.log && { echo "安装成功"; break; }
        kill -0 $PIP_PID 2>/dev/null || { echo "pip 进程退出"; break; }
    done
    python3 -c "import torch; assert torch.cuda.is_available()" \
        && echo "torch CUDA OK" || { echo "环境仍不可用，重跑本脚本续传"; exit 1; }
fi

echo "== [2/4] 数据自检 =="
if [ -f $DS/.setup_verified ]; then
    echo "数据已验证过，跳过"
else
    bash $WS/retrain_server_setup.sh || { echo "数据自检未过，禁止开训"; exit 1; }
    touch $DS/.setup_verified
fi

echo "== [3/4] 启动训练 =="
if pgrep -f 'train_model_a_retr[a]in' > /dev/null; then
    echo "训练已在运行，跳过启动"
else
    nohup python3 $WS/train_model_a_retrain.py \
        --data $DS/data.yaml --init $WS/pretrain/best.pt --name y11m_s960_v2 \
        > $WS/train_v2.log 2>&1 &
    sleep 5
    pgrep -f 'train_model_a_retr[a]in' > /dev/null && echo "训练进程已启动" || { echo "训练启动失败，查 $WS/train_v2.log"; exit 1; }
fi

echo "== [4/4] 状态 =="
tail -5 $WS/train_v2.log
echo "GO 脚本完成。后续查进度：tail $WS/train_v2.log"
