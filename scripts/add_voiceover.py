#!/usr/bin/env python3
"""Generate voiceover segments and merge with demo video"""
import subprocess, os, json

VIDEO = "/Users/jackyleung/hermes-invest/demo_video.mp4"
OUTPUT = "/Users/jackyleung/hermes-invest/demo_video_vo.mp4"
AUDIO_DIR = "/tmp/hermes_vo"

os.makedirs(AUDIO_DIR, exist_ok=True)

# Voiceover script — timestamps match the video scenes
# Scene 1 (0-5s): Hook
# Scene 2 (5-14s): Architecture
# Scene 3 (14-25s): Terminal Demo
# Scene 4 (25-32s): Results
# Scene 5 (32-38s): Outro

segments = [
    (0.0, 5.0, "scene1", 
     "Algorithmic trading is complex. Data feeds, backtesting, risk management, two AM margin calls. "
     "Most people give up before they start. What if your investment system automated everything, and got better every month?"),
    
    (5.0, 14.0, "scene2",
     "Meet Hermes Invest. A user subscribes via Stripe for forty nine dollars a month. "
     "Hermes Agent orchestrates everything: scanning fifty Hong Kong stocks every ten minutes using Donchian Channels, "
     "protected by RiskGuard stop loss engine. Every month, a genetic algorithm runs on NVIDIA to optimize the strategy. "
     "Real time alerts go out via Telegram."),
    
    (14.0, 25.0, "scene3",
     "Here's the system in action. Three cron jobs: risk monitor every ten minutes, "
     "Donchian signal scan daily at four PM, and monthly GA optimization. "
     "Running the risk scan now: checking active positions, verifying stop losses. "
     "The Stripe dashboard shows twelve active subscribers, five hundred eighty eight dollars monthly recurring revenue, "
     "at eighty five percent net margin. And the GA optimizer runs one hundred generations of evolution, "
     "converging on the optimal portfolio allocation."),
    
    (25.0, 32.0, "scene4",
     "The results speak for themselves. Fifty stocks monitored around the clock. "
     "Five hundred eighty eight dollars in monthly recurring revenue, fully self funding. "
     "Thirty six percent Sharpe ratio improvement from GA optimization. "
     "Max drawdown cut from twenty eight percent to twelve percent. "
     "Strategy optimization went from manual tweaking to automated monthly runs on NVIDIA. "
     "Notifications upgraded from checking charts to real time Telegram alerts."),
    
    (32.0, 38.0, "scene5",
     "Hermes Invest. We don't trade. We optimize. "
     "Powered by Hermes Agent, NVIDIA, and Stripe. "
     "Built for the Nous Research Accelerated Business Hackathon.")
]

# Generate audio for each segment
print("Generating voiceover segments...")
audio_files = []
for start, end, name, text in segments:
    out_path = f"{AUDIO_DIR}/{name}.mp3"
    print(f"  [{start:.0f}s-{end:.0f}s] {name} ({len(text)} chars)")
    
    # Use text_to_speech - we'll do this via shell command
    # For now, let's use the Edge TTS engine
    audio_files.append((start, end, name, out_path))

# Since we can't easily call text_to_speech from a script, 
# let's use python with edge-tts if available
try:
    import edge_tts
    HAS_EDGE = True
except:
    HAS_EDGE = False

print(f"Edge TTS available: {HAS_EDGE}")
