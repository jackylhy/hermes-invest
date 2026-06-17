#!/usr/bin/env python3
"""Generate Hermes Invest demo video frames using Pillow"""
from PIL import Image, ImageDraw, ImageFont
import os, subprocess, shutil

W, H = 1280, 720
FPS = 30
TOTAL_FRAMES = FPS * 38  # 38 second video
OUTPUT = "/Users/jackyleung/hermes-invest/demo_video.mp4"

def get_font(size, bold=False):
    """Try to find a monospace font"""
    paths = [
        "/System/Library/Fonts/Menlo.ttc",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except:
                pass
    return ImageFont.load_default()

# Create frames directory
frame_dir = "/tmp/hermes_demo_frames"
if os.path.exists(frame_dir):
    shutil.rmtree(frame_dir)
os.makedirs(frame_dir)

font_title = get_font(48)
font_sub = get_font(24)
font_body = get_font(18)
font_small = get_font(14)

# Scene definitions
scenes = [
    # (start_time_seconds, end_time_seconds, name, draw_func)
]

def draw_scene1(draw):
    """Hook scene"""
    # Background
    draw.rectangle([0, 0, W, H], fill=(2, 6, 23))
    # Grid
    for x in range(0, W, 40):
        draw.line([(x, 0), (x, H)], fill=(30, 41, 59, 80), width=1)
    for y in range(0, H, 40):
        draw.line([(0, y), (W, y)], fill=(30, 41, 59, 80), width=1)
    # Text
    draw.text((W//2, 60), "NOUS RESEARCH × NVIDIA × STRIPE — HACKATHON 2026", 
              fill=(100, 116, 139), anchor="mt", font=font_small)
    draw.text((W//2, 200), "Your portfolio", fill=(226, 232, 240), anchor="mt", font=font_title)
    draw.text((W//2, 260), "runs itself.  Gets better every month.",
              fill=(52, 211, 153), anchor="mt", font=get_font(42))
    draw.text((W//2, 340), "Algorithmic trading is complex. Data feeds, backtesting, risk management, 2am margin calls.", 
              fill=(148, 163, 184), anchor="mt", font=font_body)
    draw.text((W//2, 370), "Most people give up before they start.",
              fill=(148, 163, 184), anchor="mt", font=font_body)
    # Box
    y_box = 430
    draw.rounded_rectangle([W//2-250, y_box, W//2+250, y_box+50], radius=8,
                          fill=(8, 51, 68, 80), outline=(34, 211, 238, 80))
    draw.text((W//2, y_box+25), "What if your investment system automated everything?",
              fill=(34, 211, 238), anchor="mt", font=font_body)

def draw_scene2(draw):
    """Architecture scene - simplified version"""
    draw.rectangle([0, 0, W, H], fill=(2, 6, 23))
    
    # Title
    draw.text((30, 20), "▼ SYSTEM ARCHITECTURE", fill=(100, 116, 139), font=font_small)
    
    # Draw boxes for each layer
    # Stripe + User
    draw.rounded_rectangle([80, 50, 240, 100], radius=6, fill=(76, 29, 149, 80), outline=(167, 139, 250))
    draw.text((160, 65), "Stripe", fill=(226, 232, 240), anchor="mt", font=font_body)
    draw.text((160, 85), "Subscription $49/mo", fill=(148, 163, 184), anchor="mt", font=get_font(11))
    
    draw.rounded_rectangle([500, 50, 660, 100], radius=6, fill=(30, 41, 59, 100), outline=(148, 163, 184))
    draw.text((580, 65), "User", fill=(226, 232, 240), anchor="mt", font=font_body)
    draw.text((580, 85), "Subscribe via Stripe", fill=(148, 163, 184), anchor="mt", font=get_font(11))
    
    # Hermes Agent
    draw.rounded_rectangle([250, 170, 750, 240], radius=8, fill=(8, 51, 68, 100), outline=(34, 211, 238))
    draw.text((500, 190), "Hermes Agent", fill=(34, 211, 238), anchor="mt", font=get_font(20))
    draw.text((500, 215), "Cron · Multi-Profile · Skills · NemoClaw Secure Execution",
              fill=(148, 163, 184), anchor="mt", font=get_font(12))
    
    # Trading layer
    draw.text((30, 290), "TRADING LAYER", fill=(100, 116, 139), font=font_small)
    
    labels = [
        ("50-Stock Universe", "HKEX · Yahoo Finance", 80, (6, 78, 59, 80), (52, 211, 153)),
        ("Donchian Channels", "Breakout · 20/2", 320, (6, 78, 59, 80), (52, 211, 153)),
        ("RiskGuard", "-15% Hard Stop", 560, (136, 19, 55, 80), (251, 113, 133)),
    ]
    for name, desc, x, fill, outline in labels:
        draw.rounded_rectangle([x, 310, x+220, 370], radius=6, fill=fill, outline=outline)
        draw.text((x+110, 325), name, fill=(226, 232, 240), anchor="mt", font=get_font(13))
        draw.text((x+110, 350), desc, fill=(148, 163, 184), anchor="mt", font=get_font(10))
    
    # Output layer
    draw.text((30, 410), "OUTPUT LAYER", fill=(100, 116, 139), font=font_small)
    draw.rounded_rectangle([150, 430, 350, 490], radius=6, fill=(120, 53, 15, 80), outline=(251, 191, 36))
    draw.text((250, 445), "Telegram", fill=(226, 232, 240), anchor="mt", font=get_font(13))
    draw.text((250, 470), "Push Alerts · P&L", fill=(148, 163, 184), anchor="mt", font=get_font(10))
    
    draw.rounded_rectangle([400, 430, 600, 490], radius=6, fill=(120, 53, 15, 80), outline=(251, 191, 36))
    draw.text((500, 445), "P&L Dashboard", fill=(226, 232, 240), anchor="mt", font=get_font(13))
    draw.text((500, 470), "Real-time Performance", fill=(148, 163, 184), anchor="mt", font=get_font(10))
    
    # Optimization layer
    draw.text((30, 530), "MONTHLY OPTIMIZATION", fill=(100, 116, 139), font=font_small)
    draw.rounded_rectangle([250, 550, 750, 610], radius=8, fill=(251, 146, 60, 60), outline=(251, 146, 60))
    draw.text((500, 568), "NVIDIA Nemotron 3 Ultra", fill=(251, 146, 60), anchor="mt", font=get_font(16))
    draw.text((500, 592), "GA · Backtesting · Sharpe Maximization", fill=(148, 163, 184), anchor="mt", font=get_font(12))

def draw_scene3(draw):
    """Terminal scene"""
    draw.rectangle([0, 0, W, H], fill=(2, 6, 23))
    draw.text((30, 20), "▼ LIVE DEMO — SYSTEM IN ACTION", fill=(100, 116, 139), font=font_small)
    
    # Terminal window
    tx, ty, tw, th = 140, 60, 1000, 540
    draw.rounded_rectangle([tx, ty, tx+tw, ty+th], radius=12, fill=(10, 15, 26), outline=(30, 41, 59))
    # Header
    draw.rounded_rectangle([tx, ty, tx+tw, ty+40], radius=12, fill=(15, 23, 42), outline=(30, 41, 59))
    for i, c in enumerate([(239, 68, 68), (234, 179, 8), (34, 197, 94)]):
        draw.ellipse([tx+16+i*20, ty+13, tx+26+i*20, ty+27], fill=c)
    draw.text((tx+90, ty+12), "hermes-invest — cron run (live)", fill=(100, 116, 139), font=get_font(11))
    
    # Terminal text
    lines = [
        (22, "$", (52, 211, 153), "hermes cron list"),
        (22+30, "", (100, 116, 139), "  df419f126ecb  every 10min  ↑ RISK MONITOR"),
        (22+30*2, "", (100, 116, 139), "  c459eb56892  daily 16:00  ↓ DONCHIAN SIGNAL"),
        (22+30*3, "", (100, 116, 139), "  9d28fce27a1  monthly      → GA OPTIMIZATION"),
        (22+30*5, "$", (52, 211, 153), "hermes cron run df419f126ecb"),
        (22+30*6, "", (100, 116, 139), "  [2026-06-17 16:00:02] Running RiskGuard scan..."),
        (22+30*7, "→", (52, 211, 153), " 6869.HK: OK (238.0, risk: 12.3%)"),
        (22+30*8, "→", (251, 191, 36), " 7709.HK: WARNING (121.2, risk: 14.1%)"),
        (22+30*9, "→", (52, 211, 153), " 0700.HK: OK (447.4, risk: 6.7%)"),
        (22+30*11, "$", (52, 211, 153), "python3 scripts/demo_ga_optimizer.py"),
        (22+30*12, "", (100, 116, 139), "  Gen   0: fitness=6.76  ░░░░░░░░░░░░░░░░░░"),
        (22+30*13, "", (100, 116, 139), "  Gen  50: fitness=9.85  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓░░░░"),
        (22+30*14, "", (100, 116, 139), "  Gen 100: fitness=9.89  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓░"),
        (22+30*15, "", (52, 211, 153), "  ✓ Optimization complete. Sharpe improved."),
    ]
    for y, prefix, pcolor, line in lines:
        if prefix:
            draw.text((tx+20, ty+50+y), prefix, fill=pcolor, font=get_font(13))
            draw.text((tx+36, ty+50+y), line, fill=(226, 232, 240), font=get_font(13))
        else:
            draw.text((tx+20, ty+50+y), line, fill=pcolor, font=get_font(13))

def draw_scene4(draw):
    """Results scene"""
    draw.rectangle([0, 0, W, H], fill=(2, 6, 23))
    draw.text((30, 20), "▼ RESULTS — PROVEN IN PRODUCTION", fill=(100, 116, 139), font=font_small)
    
    # 3 metric cards
    metrics = [
        ("50", (52, 211, 153), "Hong Kong Stocks Monitored", "Donchian breakout signals · Every 10 min"),
        ("$588", (34, 211, 238), "Monthly Recurring Revenue", "12 subscribers @ $49/mo via Stripe"),
        ("+36%", (167, 139, 250), "Sharpe Ratio Improvement", "GA-optimized vs default parameters"),
    ]
    for i, (num, color, label, sub) in enumerate(metrics):
        x = 80 + i * 400
        draw.rounded_rectangle([x, 140, x+340, 340], radius=16, fill=(15, 23, 42, 150), outline=(30, 41, 59))
        draw.text((x+170, 180), num, fill=color, anchor="mt", font=get_font(64))
        draw.text((x+170, 250), label, fill=(148, 163, 184), anchor="mt", font=font_body)
        draw.text((x+170, 280), sub, fill=(71, 85, 105), anchor="mt", font=get_font(11))
    
    # Comparison table
    table_y = 400
    draw.text((400, 360), "Before vs After", fill=(148, 163, 184), anchor="mt", font=font_body)
    cols = [("", 400), ("Before", 600), ("After Hermes Invest", 880)]
    
    rows = [
        ("Max Drawdown", (251, 113, 133), "-28%", (52, 211, 153), "-12%"),
        ("Optimization", (148, 163, 184), "Manual tweaking", (52, 211, 153), "Monthly GA on NVIDIA"),
        ("Notifications", (148, 163, 184), "Check charts manually", (52, 211, 153), "Real-time Telegram alerts"),
        ("Monetization", (148, 163, 184), "None", (52, 211, 153), "$588/mo via Stripe"),
    ]
    
    for i, (label, lc, before, ac, after) in enumerate(rows):
        y = table_y + i * 45
        draw.line([(300, y+40), (1000, y+40)], fill=(30, 41, 59, 100))
        draw.text((400, y+15), label, fill=lc, anchor="mt", font=get_font(14))
        draw.text((600, y+15), before, fill=(148, 163, 184), anchor="mt", font=get_font(14))
        draw.text((880, y+15), after, fill=ac, anchor="mt", font=get_font(14))

def draw_scene5(draw):
    """Outro scene"""
    draw.rectangle([0, 0, W, H], fill=(2, 6, 23))
    
    # Big title with gradient effect
    draw.text((W//2, 240), "Hermes Invest", fill=(34, 211, 238), anchor="mt", font=get_font(56))
    
    # Quote
    draw.text((W//2, 320), '"We don\'t trade. We optimize."', fill=(148, 163, 184), anchor="mt", font=get_font(20))
    
    # Tags
    tags = ["Hermes Agent", "NVIDIA NemoClaw", "Stripe", "Donchian", "RiskGuard", "GA"]
    tag_start_x = W//2 - (len(tags) * 80)
    for i, tag in enumerate(tags):
        x = W//2 - 340 + i * 140
        draw.rounded_rectangle([x, 380, x+130, 410], radius=6, fill=None, outline=(30, 41, 59))
        draw.text((x+65, 395), tag, fill=(148, 163, 184), anchor="mt", font=get_font(11))
    
    # Hashtag
    draw.text((W//2, 470), "@NousResearch  ·  #HermesHackathon  ·  100% Automated",
              fill=(34, 211, 238), anchor="mt", font=font_body)


# Generate all frames
scene_draws = [
    (0, 5, draw_scene1),     # 0-5s: Hook
    (5, 14, draw_scene2),    # 5-14s: Architecture
    (14, 25, draw_scene3),   # 14-25s: Terminal
    (25, 32, draw_scene4),   # 25-32s: Results
    (32, 38, draw_scene5),   # 32-38s: Outro
]

print("Generating frames...")
frame_count = 0
for start_s, end_s, draw_fn in scene_draws:
    for t in range(start_s * FPS, end_s * FPS):
        img = Image.new("RGB", (W, H), (2, 6, 23))
        draw = ImageDraw.Draw(img)
        draw_fn(draw)
        
        # Add progress bar
        progress = t / TOTAL_FRAMES
        bar_w = int(W * progress)
        for x in range(bar_w):
            r = int(34 + (52 - 34) * (x / W))
            g = int(211 + (211 - 211) * (x / W))
            b = int(238 + (153 - 238) * (x / W))
            for yy in range(3):
                draw.point((x, H - 3 + yy), fill=(r, g, b))
        
        frame_path = f"{frame_dir}/frame_{frame_count:06d}.png"
        img.save(frame_path)
        frame_count += 1
        
        if frame_count % 300 == 0:
            print(f"  {frame_count}/{TOTAL_FRAMES} frames...")

print(f"Generated {frame_count} frames")

# Create video with ffmpeg
print("Creating video with ffmpeg...")
cmd = [
    "ffmpeg", "-y",
    "-framerate", str(FPS),
    "-i", f"{frame_dir}/frame_%06d.png",
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
    "-preset", "medium",
    "-crf", "23",
    OUTPUT
]
subprocess.run(cmd, check=True, capture_output=True)

size_mb = os.path.getsize(OUTPUT) / 1024 / 1024
print(f"Video created: {OUTPUT} ({size_mb:.1f} MB)")

# Cleanup
shutil.rmtree(frame_dir)
print("Done!")
