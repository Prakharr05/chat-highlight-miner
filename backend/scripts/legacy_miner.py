import json
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path

# --- CONFIG ---
INPUT_FILE = "techno_test.json"
VIDEO_ID = "HZiOKa3BQ"
BUCKET_SECONDS = 5            # window size for rate calc
BASELINE_WINDOW = 60          # rolling baseline = 60 buckets = 5 min
SPIKE_Z = 2.5                 # z-score threshold for "spike"
CLUSTER_GAP_SECONDS = 30      # merge spikes within 30s
LEAD = 15                     # clip starts 15s before peak
TAIL = 30                     # clip ends 30s after peak
TOP_N = 15
SUPERCHAT_WEIGHT = 3.0
MEMBER_WEIGHT = 1.5
SKIP_HEAD_TAIL_SECONDS = 90   # drop noisy first/last 90s

# --- LOAD ---
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    raw = json.load(f)

rows = []
for m in raw:
    try:
        t_sec = int(m["video_offset_ms"]) / 1000.0
    except (KeyError, ValueError, TypeError):
        continue
    is_super = bool(m.get("purchase_amount"))
    badges = m.get("badges") or []
    is_member = any("member" in str(b).lower() or "sponsor" in str(b).lower() for b in badges)
    weight = SUPERCHAT_WEIGHT if is_super else (MEMBER_WEIGHT if is_member else 1.0)
    rows.append({"t": t_sec, "msg": m.get("comment", ""), "weight": weight,
                 "is_super": is_super, "author": m.get("user_display_name", "")})

df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
print(f"Loaded {len(df)} messages, span {df['t'].min():.0f}s – {df['t'].max():.0f}s")

# --- BUCKET ---
df["bucket"] = (df["t"] // BUCKET_SECONDS).astype(int)
rate = df.groupby("bucket")["weight"].sum()

# Fill empty buckets with 0 across full span
all_buckets = pd.Series(0.0, index=range(int(df["bucket"].min()), int(df["bucket"].max()) + 1))
rate = rate.reindex(all_buckets.index, fill_value=0.0)

# --- ROLLING BASELINE + Z-SCORE ---
rolling = rate.rolling(BASELINE_WINDOW, center=True, min_periods=10)
baseline = rolling.median()
std = rolling.std().replace(0, np.nan)
z = (rate - baseline) / std
z = z.fillna(0)

# --- SPIKE DETECTION ---
spike_buckets = z[z > SPIKE_Z].index.tolist()

# Drop noisy head/tail
min_b = int(SKIP_HEAD_TAIL_SECONDS / BUCKET_SECONDS)
max_b = int((df["t"].max() - SKIP_HEAD_TAIL_SECONDS) / BUCKET_SECONDS)
spike_buckets = [b for b in spike_buckets if min_b <= b <= max_b]

# --- CLUSTER ADJACENT SPIKES ---
clusters = []
current = []
gap_buckets = CLUSTER_GAP_SECONDS // BUCKET_SECONDS
for b in spike_buckets:
    if not current or b - current[-1] <= gap_buckets:
        current.append(b)
    else:
        clusters.append(current)
        current = [b]
if current:
    clusters.append(current)

# --- BUILD HIGHLIGHTS ---
highlights = []
for cluster in clusters:
    peak_b = max(cluster, key=lambda b: z[b])
    peak_t = peak_b * BUCKET_SECONDS
    peak_z = float(z[peak_b])
    msg_count = int(rate.loc[cluster].sum())

    # Sample top messages in cluster window
    window_df = df[(df["bucket"] >= cluster[0]) & (df["bucket"] <= cluster[-1])]
    sample_msgs = window_df.sample(min(5, len(window_df)))["msg"].tolist() if len(window_df) else []

    clip_in = max(0, peak_t - LEAD)
    clip_out = peak_t + TAIL
    highlights.append({
        "peak_t": peak_t,
        "clip_in": clip_in,
        "clip_out": clip_out,
        "peak_z": round(peak_z, 2),
        "weighted_msgs": msg_count,
        "had_superchat": bool(window_df["is_super"].any()) if len(window_df) else False,
        "sample": sample_msgs,
        "jump_url": f"https://youtube.com/watch?v={VIDEO_ID}&t={int(clip_in)}s",
    })

# --- RANK & PRINT ---
highlights.sort(key=lambda h: h["peak_z"], reverse=True)
top = highlights[:TOP_N]

print(f"\nFound {len(highlights)} highlight candidates. Top {len(top)}:\n")
for i, h in enumerate(top, 1):
    mins, secs = divmod(int(h["peak_t"]), 60)
    super_tag = " 💰" if h["had_superchat"] else ""
    print(f"#{i}  {mins:02d}:{secs:02d}  z={h['peak_z']}  msgs={h['weighted_msgs']}{super_tag}")
    print(f"     {h['jump_url']}")
    for s in h["sample"][:3]:
        print(f"     › {s}")
    print()