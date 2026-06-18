import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

CHAT_FILE = "T5Q8c5PZmpw_chat.json"
INFO_FILE = "T5Q8c5PZmpw.info.json"
VIDEO_ID  = "T5Q8c5PZmpw"

# --- Load chat ---
with open(CHAT_FILE, "r", encoding="utf-8") as f:
    chat = json.load(f)
chat_times = np.array([
    int(m["video_offset_ms"]) / 1000.0
    for m in chat if m.get("video_offset_ms") not in (None, "")
])
print(f"Loaded {len(chat_times)} chat messages, "
      f"span {chat_times.min():.0f}s – {chat_times.max():.0f}s")

# --- Load heatmap ---
with open(INFO_FILE, "r", encoding="utf-8") as f:
    info = json.load(f)
heatmap = info.get("heatmap") or []
if not heatmap:
    raise SystemExit("No heatmap data — VOD probably too fresh, try an older one.")

hm = pd.DataFrame(heatmap)
print(f"Loaded {len(hm)} heatmap segments, "
      f"span {hm['start_time'].min():.0f}s – {hm['end_time'].max():.0f}s")

# --- Sanity check coverage ---
chat_max = chat_times.max()
video_end = hm["end_time"].max()
if chat_max < video_end * 0.9:
    print(f"\n⚠️  Chat covers only {chat_max:.0f}s of a {video_end:.0f}s video. "
          f"Correlation will be unreliable on the missing tail.")

# --- Bin chat into heatmap segments ---
hm["chat_count"] = hm.apply(
    lambda r: int(((chat_times >= r["start_time"]) & (chat_times < r["end_time"])).sum()),
    axis=1,
)

# Normalize chat_count to 0-1 for visual comparison
window = 30  # 30 segments ≈ 5 min of rolling baseline if ~10s each
chat_series = hm["chat_count"].astype(float)
rolling_mean = chat_series.rolling(window, center=True, min_periods=5).mean()
rolling_std  = chat_series.rolling(window, center=True, min_periods=5).std().replace(0, np.nan)
hm["chat_z"] = ((chat_series - rolling_mean) / rolling_std).fillna(0)
# Then min-max scale chat_z to 0-1 just for plotting
zmin, zmax = hm["chat_z"].min(), hm["chat_z"].max()
hm["chat_norm"] = (hm["chat_z"] - zmin) / (zmax - zmin) if zmax > zmin else 0.0
# And recompute correlations on hm["chat_z"] vs hm["value"]

# --- Correlations ---
mask = hm["chat_count"] > 0  # only segments where we have chat data
pearson_r, p_p = pearsonr(hm.loc[mask, "value"], hm.loc[mask, "chat_norm"])
spearman_r, p_s = spearmanr(hm.loc[mask, "value"], hm.loc[mask, "chat_norm"])

print(f"\nPearson  r = {pearson_r:+.3f}  (p = {p_p:.4f})")
print(f"Spearman r = {spearman_r:+.3f}  (p = {p_s:.4f})")

# --- Where the top moments are ---
top_heatmap = hm.nlargest(5, "value")[["start_time", "value", "chat_count"]]
top_chat    = hm.nlargest(5, "chat_count")[["start_time", "value", "chat_count"]]
print("\nTop 5 by Most Replayed:")
print(top_heatmap.to_string(index=False))
print("\nTop 5 by chat volume:")
print(top_chat.to_string(index=False))

# --- Plot ---
fig, ax = plt.subplots(figsize=(14, 6))
t_min = hm["start_time"] / 60.0
ax.plot(t_min, hm["value"],     label="Most Replayed (ground truth)", linewidth=2.2, color="#d62728")
ax.plot(t_min, hm["chat_norm"], label="Chat velocity (normalized)",    linewidth=1.8, color="#1f77b4", alpha=0.75)
ax.set_xlabel("Video time (minutes)")
ax.set_ylabel("Normalized intensity (0–1)")
ax.set_title(f"Chat velocity vs. Most Replayed  —  Pearson r = {pearson_r:+.3f}")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("validation.png", dpi=130)
plt.show()
print("\nSaved: validation.png")