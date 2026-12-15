"""语音版报警音频响度归一化（在 generate_voice_sounds.ps1 之后运行）。

TTS 原始输出峰值不一致，归一化到四级递进：
WARNING 60% → DANGER 80% → CRITICAL 100%，提示音 70%。
仅调整振幅，不改采样率/时长（pygame 对任意 PCM 采样率均可播放）。
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

TARGETS = {
    "warning.wav": 0.60,
    "danger.wav": 0.80,
    "critical.wav": 1.00,
    "baseline_done.wav": 0.70,
}


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    voice_dir = root / "assets" / "sounds" / "voice"
    for name, target in TARGETS.items():
        path = voice_dir / name
        if not path.exists():
            print(f"跳过（不存在）: {path}")
            continue
        with wave.open(str(path), "rb") as w:
            sr, ch, sw, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
            data = np.frombuffer(w.readframes(frames), dtype=np.int16)
        audio = data.reshape(-1, ch).astype(np.float64) / 32767.0
        peak = np.abs(audio).max()
        if peak > 0:
            audio = audio / peak * target
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(ch)
            w.setsampwidth(sw)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        print(f"{name}: {frames/sr:.2f}s {sr}Hz 峰值 {peak:.2f} → {target:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
