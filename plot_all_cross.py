import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

def plot_grid(rows, suptitle, out_name):
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.2 * n_cols + 1.3, 2.7 * n_rows + 1.0),
        dpi=300, sharey=True, sharex=True, squeeze=False
    )
    last_img = None

    for r_idx, row in enumerate(rows):
        for c_idx in range(n_cols):
            ax = axes[r_idx, c_idx]
            fname, title = row[c_idx]
            if not os.path.exists(fname):
                ax.text(0.5, 0.5, f"Missing:\n{fname}", ha="center", va="center", color="red")
                ax.set_title(title, fontsize=9)
                continue
            y, sr = librosa.load(fname, sr=16000)
            dur = len(y) / sr
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
            S_dB = librosa.power_to_db(S, ref=np.max)
            last_img = librosa.display.specshow(S_dB, x_axis="time", y_axis="mel", sr=sr, ax=ax, cmap="magma")
            ax.set_title(f"{title} ({dur:.2f}s)", fontsize=9.5, pad=4)
            if c_idx != 0:
                ax.set_ylabel("")
            if r_idx != n_rows - 1:
                ax.set_xlabel("")

    top_margin = 1 - (0.65 / (2.7 * n_rows + 1.0))
    bottom_margin = 0.45 / (2.7 * n_rows + 1.0)
    fig.subplots_adjust(left=0.06, right=0.91, top=top_margin, bottom=bottom_margin, wspace=0.08, hspace=0.32)
    cbar_ax = fig.add_axes([0.925, bottom_margin, 0.015, top_margin - bottom_margin])
    if last_img is not None:
        fig.colorbar(last_img, cax=cbar_ax, format="%+2.0f dB")

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.975)
    plt.savefig(out_name)
    plt.close(fig)
    print(f"已生成: {out_name}")

# 图 1：无雨声三步纠因全链路矩阵
plot_grid(
    rows=[
        [("gr0_constant_high.wav", "gr0 (w=15, Empty Neg): Const High"),
         ("gr0_cosine_decay.wav", "gr0 (w=15, Empty Neg): Cosine"),
         ("gr0_inverse_increase.wav", "gr0 (w=15, Empty Neg): Inverse")],
        [("gr1_constant_high.wav", "gr1 (w=15, Def Neg): Const High"),
         ("gr1_cosine_decay.wav", "gr1 (w=15, Def Neg): Cosine"),
         ("gr1_inverse_increase.wav", "gr1 (w=15, Def Neg): Inverse")],
        [("grl1_constant_high.wav", "grl1 (loud rain): Const High"),
         ("grl1_cosine_decay.wav", "grl1 (loud rain): Cosine"),
         ("grl1_inverse_increase.wav", "grl1 (loud rain): Inverse")],
        [("grr1_constant_high.wav", "grr1 (rain first): Const High"),
         ("grr1_cosine_decay.wav", "grr1 (rain first): Cosine"),
         ("grr1_inverse_increase.wav", "grr1 (rain first): Inverse")],
    ],
    suptitle="Ablation 1: Missing Rain Root-Cause Analysis (Neg Prompt / Adjective / Word Order)",
    out_name="fig_rain_ablation.png",
)

# 图 2：负面提示词对自然宽频噪声的影响（踩落叶 f vs f1 vs f0）
plot_grid(
    rows=[
        [("f_constant_high.wav", "f (w=6, Def Neg): Const High"),
         ("f_cosine_decay.wav", "f (w=6, Def Neg): Cosine"),
         ("f_inverse_increase.wav", "f (w=6, Def Neg): Inverse")],
        [("f1_constant_high.wav", "f1 (w=15, Def Neg): Const High"),
         ("f1_cosine_decay.wav", "f1 (w=15, Def Neg): Cosine"),
         ("f1_inverse_increase.wav", "f1 (w=15, Def Neg): Inverse")],
        [("f0_constant_high.wav", "f0 (w=15, Empty Neg): Const High"),
         ("f0_cosine_decay.wav", "f0 (w=15, Empty Neg): Cosine"),
         ("f0_inverse_increase.wav", "f0 (w=15, Empty Neg): Inverse")],
    ],
    suptitle="Ablation 2: Effect of Negative Prompt on Natural Broadband Transients (Leaves)",
    out_name="fig_f_neg_prompt.png",
)

# 图 3：纯吉他 vs 吉他+雨声（w=6 与 w=15 双权重对照）
plot_grid(
    rows=[
        [("g_constant_high.wav", "g (w=6, Guitar): Const High"),
         ("g_cosine_decay.wav", "g (w=6, Guitar): Cosine"),
         ("g_inverse_increase.wav", "g (w=6, Guitar): Inverse")],
        [("gr_constant_high.wav", "gr (w=6, Guitar+Rain): Const High"),
         ("gr_cosine_decay.wav", "gr (w=6, Guitar+Rain): Cosine"),
         ("gr_inverse_increase.wav", "gr (w=6, Guitar+Rain): Inverse")],
        [("g1_constant_high.wav", "g1 (w=15, Guitar): Const High"),
         ("g1_cosine_decay.wav", "g1 (w=15, Guitar): Cosine"),
         ("g1_inverse_increase.wav", "g1 (w=15, Guitar): Inverse")],
        [("gr1_constant_high.wav", "gr1 (w=15, Guitar+Rain): Const High"),
         ("gr1_cosine_decay.wav", "gr1 (w=15, Guitar+Rain): Cosine"),
         ("gr1_inverse_increase.wav", "gr1 (w=15, Guitar+Rain): Inverse")],
    ],
    suptitle="Ablation 3: Guitar Only vs. Guitar+Rain Across CFG Weights (w_max=6 vs. 15)",
    out_name="fig_g_vs_gr.png",
)

# 图 4：概念绑定与风格词对照（cl vs cl1 vs j1）
plot_grid(
    rows=[
        [("cl_constant_high.wav", "cl (w=6, Cry+Laugh): Const High"),
         ("cl_cosine_decay.wav", "cl (w=6, Cry+Laugh): Cosine"),
         ("cl_inverse_increase.wav", "cl (w=6, Cry+Laugh): Inverse")],
        [("cl1_constant_high.wav", "cl1 (w=15, Cry+Laugh): Const High"),
         ("cl1_cosine_decay.wav", "cl1 (w=15, Cry+Laugh): Cosine"),
         ("cl1_inverse_increase.wav", "cl1 (w=15, Cry+Laugh): Inverse")],
        [("j1_constant_high.wav", "j1 (w=15, Jazz Style): Const High"),
         ("j1_cosine_decay.wav", "j1 (w=15, Jazz Style): Cosine"),
         ("j1_inverse_increase.wav", "j1 (w=15, Jazz Style): Inverse")],
    ],
    suptitle="Ablation 4: Explicit Dual-Source Alternation (cl/cl1) vs. Holistic Style (j1)",
    out_name="fig_cl_vs_j.png",
)
