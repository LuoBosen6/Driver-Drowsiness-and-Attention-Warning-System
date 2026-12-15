# 中文语音版报警音频生成脚本（Windows 自带 System.Speech TTS，无需新依赖）
# 输出 assets/sounds/voice/*.wav；切换语音版：config.yaml 的 alarm.sound_dir 改为 "assets/sounds/voice/"
# 注意：本文件必须保持 UTF-8 with BOM 编码（PowerShell 5.1 无 BOM 时按 ANSI 解析中文会乱码）
# 生成后请运行 scripts/normalize_voice.py 归一化响度（保持 WARNING→DANGER→CRITICAL 递进）

Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice("Microsoft Huihui Desktop")
$s.Rate = -1   # 比正常语速稍慢，报警更清晰

$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "assets\sounds\voice"
New-Item -ItemType Directory -Force -Path $out | Out-Null

$lines = [ordered]@{
  "warning"       = "请注意，您的驾驶状态异常，请保持注意力"
  "danger"        = "危险！请立即集中注意力驾驶！"
  "critical"      = "严重疲劳驾驶！请立即靠边停车休息！"
  "baseline_done" = "基线采集完成，开始实时检测"
}

foreach ($k in $lines.Keys) {
  $p = Join-Path $out ($k + ".wav")
  $s.SetOutputToWaveFile($p)
  $s.Speak($lines[$k])
  $s.SetOutputToNull()
  Write-Output ("生成 " + $p)
}
$s.Dispose()
