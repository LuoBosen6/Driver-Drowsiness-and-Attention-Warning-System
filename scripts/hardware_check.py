"""物理硬件检测（W5 硬件联调）：CH340 串口枚举 → 端口可用性 → 继电器三档电平实测。

用法（fatigue 环境）：
    python scripts/hardware_check.py           # 完整检测，含继电器动作
    python scripts/hardware_check.py --no-act  # 只查串口，不触发继电器

检测内容：
    1. 枚举所有 COM 口，按生产同款规则（描述含 CH340 / USB-SERIAL）识别 CH340
    2. 以项目波特率 9600 直接打开串口，验证端口未被其他程序占用
    3. 走 PhysicalIOController 生产路径（auto 扫描）循环
       WARNING → DANGER → CRITICAL → NONE，观察继电器/LED 是否逐档动作
    4. 结束时复位全关并断开（disconnect 内含归零指令）
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

BAUDRATE = 9600  # 与 config.yaml physical_io.baudrate 一致
DWELL_SEC = 1.2  # 每档电平保持时间，便于肉眼确认继电器动作


def stage1_enum_ports() -> list:
    """枚举串口，返回 (端口, 描述, 是否命中CH340规则) 列表。"""
    import serial.tools.list_ports

    print("[1/3] 枚举系统串口...")
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("  ✗ 未发现任何串口设备（检查 USB 线 / 驱动）")
        return []
    hits = []
    for p in ports:
        is_ch340 = "CH340" in p.description or "USB-SERIAL" in p.description.upper()
        mark = "← CH340 命中" if is_ch340 else ""
        print(f"  {p.device:8s} | {p.description} | {p.hwid} {mark}")
        if is_ch340:
            hits.append((p.device, p.description))
    if not hits:
        print("  ✗ 无端口命中 CH340 识别规则（驱动未装或非 CH340 芯片）")
    return hits


def stage2_open_test(port: str) -> bool:
    """以项目波特率直接打开串口，验证未被占用。"""
    import serial

    print(f"\n[2/3] 端口可用性测试（{port} @ {BAUDRATE}）...")
    try:
        ser = serial.Serial(port, BAUDRATE, timeout=1)
    except Exception as e:
        print(f"  ✗ 打开失败: {e}")
        print("    （若提示拒绝访问，说明被串口助手/Arduino IDE 等程序占用）")
        return False
    ser.close()
    print("  ✓ 打开/关闭成功，端口未被其他程序占用")
    return True


def stage3_relay_cycle() -> bool:
    """走生产路径 PhysicalIOController 循环三档电平。"""
    from src.physical_io import PhysicalIOController, PhysLevel

    print(f"\n[3/3] 继电器动作实测（生产路径 auto 扫描，每档 {DWELL_SEC}s）...")
    print("  请观察继电器/LED：应有 黄 → 黄+红 → 红闪 → 全关 四次变化\n")
    config = {
        "physical_io": {
            "enabled": True,
            "port": "auto",
            "baudrate": BAUDRATE,
            "led_mapping": {
                "WARNING": "yellow",
                "DANGER": "yellow_red",
                "CRITICAL": "red_flash",
            },
        }
    }
    ctrl = PhysicalIOController(config)
    if not ctrl.connect():
        print("  ✗ PhysicalIOController 连接失败（见上方日志）")
        return False
    print(f"  ✓ 已连接 {ctrl.port}")
    try:
        for level in (PhysLevel.WARNING, PhysLevel.DANGER,
                      PhysLevel.CRITICAL, PhysLevel.NONE):
            ctrl.set_level(level)
            print(f"  → {level.name:8s} 已下发")
            time.sleep(DWELL_SEC)
        print("  ✓ 四档电平已全部下发")
    finally:
        ctrl.disconnect()
        print("  ✓ 已复位全关并断开串口")
    return True


def main():
    ap = argparse.ArgumentParser(description="物理硬件检测（CH340 + 继电器）")
    ap.add_argument("--no-act", action="store_true",
                    help="只检测串口，不触发继电器动作")
    args = ap.parse_args()

    print("=" * 60)
    print("物理硬件检测：CH340 串口 + USB 继电器")
    print("=" * 60)

    hits = stage1_enum_ports()
    if not hits:
        sys.exit(1)

    ok = stage2_open_test(hits[0][0])
    if not ok:
        sys.exit(1)

    if args.no_act:
        print("\n--no-act：跳过继电器动作测试")
        print("\n结论：串口层 PASS（继电器未测）")
        return

    ok = stage3_relay_cycle()
    print("\n结论：" + ("硬件链路 PASS ✓（请人工确认刚才继电器/LED 是否逐档动作）"
                       if ok else "FAIL ✗"))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
