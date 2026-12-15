"""报警音频再生成脚本（纯 numpy + 标准库 wave，无新依赖）。

背景（2026-09-04 音频问题排查）：
- 原始素材响度金字塔倒挂——CRITICAL 峰值仅 ~37%，WARNING/DANGER 反而 ~95%，
  最高级别报警听感最弱；且采样率混杂（16k/24k）。
- 本脚本统一生成 24kHz / 单声道 / 16bit PCM，四级响度递进：
  WARNING 55% → DANGER 75% → CRITICAL 100%，另加基线采集完成提示音。

用法（在 conda 环境 fatigue 下）：
    python scripts/generate_sounds.py            # 覆盖 assets/sounds/
    python scripts/generate_sounds.py <输出目录>  # 自定义输出目录
原素材已备份于 assets/sounds/original_backup/。
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

SR = 24000  # 统一采样率（原素材 16k/24k 混杂，pygame 均可播，统一便于后续混音）
FADE_SEC = 0.005  # 每段首尾 5ms 余弦淡入淡出，消除爆音咔哒声


def _env(n: int) -> np.ndarray:
    """段内包络：两端 5ms 余弦淡入淡出，中间全幅。"""
    env = np.ones(n)
    fade = max(int(SR * FADE_SEC), 1)
    ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade)))
    env[:fade] *= ramp
    env[-fade:] *= ramp[::-1]
    return env


def _tone(freq, dur: float, peak: float) -> np.ndarray:
    """单频或双频（交替）音段。freq 传 (f1, f2) 时按半周期硬切交替。"""
    n = int(SR * dur)
    t = np.arange(n) / SR
    if isinstance(freq, tuple):
        # 按半周期轮换两个频率（传统警笛的双音质感）
        seg_len = int(SR * 0.12)
        f = np.empty(n)
        for i in range(0, n, seg_len):
            f[i : i + seg_len] = freq[(i // seg_len) % 2]
        phase = 2 * np.pi * np.cumsum(f) / SR
        wave_ = np.sin(phase)
    else:
        wave_ = np.sin(2 * np.pi * freq * t)
    return peak * wave_ * _env(n)


def _silence(dur: float) -> np.ndarray:
    return np.zeros(int(SR * dur))


def _normalize_and_write(path: Path, segments: list[np.ndarray]) -> None:
    """拼接各段写 16bit PCM WAV（各 builder 已按目标峰值定幅，无需再归一化）。"""
    audio = np.concatenate(segments)
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"  {path.name}: {len(pcm)/SR:.2f}s 峰值={np.abs(pcm).max()}")


def build_warning(out: Path) -> None:
    """WARNING（提示级）：柔和双音'叮-咚'×3，峰值 55%。"""
    peak = 0.55
    segs = []
    for _ in range(3):
        segs.append(_tone(880.0, 0.15, peak))        # 叮（A5）
        segs.append(_tone(1174.66, 0.15, peak))      # 咚（D6）
        segs.append(_silence(0.25))
    _normalize_and_write(out / "warning.wav", segs)


def build_danger(out: Path) -> None:
    """DANGER（危险级）：急促单音短促连响×8，峰值 75%。"""
    peak = 0.75
    segs = []
    for _ in range(8):
        segs.append(_tone(1000.0, 0.09, peak))
        segs.append(_silence(0.11))
    _normalize_and_write(out / "danger.wav", segs)


def build_critical(out: Path) -> None:
    """CRITICAL（严重级）：连续双频警笛 3.2s 不间断，峰值 100%。"""
    peak = 1.00
    segs = [_tone((660.0, 880.0), 3.2, peak)]
    _normalize_and_write(out / "critical.wav", segs)


def build_baseline_done(out: Path) -> None:
    """基线采集完成提示音：上行大三和弦琶音（C5-E5-G5-C6），峰值 70%。"""
    peak = 0.70
    segs = []
    for f in (523.25, 659.25, 783.99):
        segs.append(_tone(f, 0.15, peak))
        segs.append(_silence(0.05))
    segs.append(_tone(1046.5, 0.35, peak))  # 结尾长音 C6
    _normalize_and_write(out / "baseline_done.wav", segs)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "assets" / "sounds"
    print(f"生成报警音频 → {out}")
    build_warning(out)
    build_danger(out)
    build_critical(out)
    build_baseline_done(out)
    print("完成（WARNING 55% → DANGER 75% → CRITICAL 100%，采样率统一 24kHz）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
