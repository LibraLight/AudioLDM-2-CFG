import pandas as pd
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

steps = np.arange(50)
progress = steps / 49.0
w_min, w_max = 1.5, 6.0

plt.figure(figsize=(7, 4), dpi=300)
plt.plot(steps, np.full_like(progress, w_min), "--", label="Constant Low (w=1.5)")
plt.plot(steps, np.full_like(progress, w_max), "--", label="Constant High (w=6.0)")
plt.plot(steps, w_max - (w_max - w_min) * progress, label="Linear Decay (Ours)")
plt.plot(steps, w_min + 0.5 * (w_max - w_min) * (1 + np.cos(np.pi * progress)), linewidth=2.5, label="Cosine Decay (Ours)")
plt.plot(steps, w_min + (w_max - w_min) * progress, ":", label="Inverse Increase (Ablation)")
plt.xlabel("Denoising Step (t: T -> 0)")
plt.ylabel("Guidance Scale w(t)")
plt.title("Dynamic Classifier-Free Guidance Schedules")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig1_schedules.png")

fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=300, sharey=True)
compare_list = [
    ("constant_high", "Constant High (w=6.0)\nHigh-freq artifacts"),
    ("cosine_decay", "Cosine Decay (Ours)\nClean & semantically aligned"),
    ("inverse_increase", "Inverse Increase (Ablation)\nSevere late-stage distortion"),
]

for ax, (strat, title) in zip(axes, compare_list):
    y, sr = librosa.load(f"outputs/p0_{strat}.wav", sr=16000)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_dB, x_axis="time", y_axis="mel", sr=sr, ax=ax, cmap="magma")
    ax.set_title(title)

fig.colorbar(img, ax=axes, format="%+2.0f dB")
plt.savefig("fig2_spectrograms.png")

df = pd.read_csv("results.csv")
summary = df.groupby("strategy")[["clap_score", "spectral_flatness", "high_freq_ratio"]].mean()
print("\n=== Summary Table for Paper ===")
print(summary)