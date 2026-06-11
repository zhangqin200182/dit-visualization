"""
Flow Matching visualization: straight-line trajectories, velocity field,
shrinking Gaussians, and the geometric relationship between x_t, mu_t, and v.
"""

import os
import torch
import numpy as np
from sklearn.decomposition import PCA
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['PingFang HK', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

from models import FlowMatching

# ─── Config ──────────────────────────────────────────────────────────

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUT_DIR, "FM_model.pt")

os.makedirs(OUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}")

# ─── Data ────────────────────────────────────────────────────────────

transform = transforms.Compose([transforms.Pad(2), transforms.ToTensor()])
train_data = datasets.MNIST("./data", train=True, download=True, transform=transform)


# ─── Model ───────────────────────────────────────────────────────────

def get_model():
    model = FlowMatching(img_size=32, patch_size=4, embed_dim=128, depth=3)
    if os.path.exists(MODEL_PATH):
        print(f"Loading model from {MODEL_PATH}")
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    else:
        print("No checkpoint found, training FM for 100 epochs...")
        from torch.utils.data import DataLoader
        loader = DataLoader(train_data, batch_size=256, shuffle=True,
                            num_workers=0, drop_last=True)
        model = model.to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)
        for ep in range(1, 101):
            total = 0
            for x, _ in loader:
                x = x.to(DEVICE)
                loss = model.loss(x)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
            if ep % 10 == 0:
                print(f"  Epoch {ep}/100 — loss: {total / len(loader):.4f}")
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")
    return model.to(DEVICE)


def pick_images(n):
    """Pick one image per digit class."""
    imgs = []
    seen = set()
    for img, label in train_data:
        if label not in seen:
            imgs.append(img)
            seen.add(label)
        if len(seen) >= n:
            break
    return torch.stack(imgs).to(DEVICE)


# ─── Plot: FM Geometry — trajectory + velocity + shrinking Gaussians ──

def plot_fm_geometry(model):
    """
    For several (epsilon, x0) pairs, visualize in PCA space:
    1. Straight-line sample trajectory: x_t = (1-t)*eps + t*x0
    2. Velocity arrows v = x0 - eps along the trajectory
    3. Mean line: mu_t = t*x0, with shrinking Gaussian circles radius ~ (1-t)
    4. Connection lines from mu_t to x_t showing x_t = mu_t + (1-t)*eps
    """

    N_TRAJ = 4
    N_TIME = 8  # number of time points to show
    ts = np.linspace(0, 1, N_TIME)

    x0_batch = pick_images(N_TRAJ)
    x0_norm = x0_batch * 2 - 1  # [0,1] -> [-1,1]

    eps_batch = torch.randn_like(x0_norm)

    # Compute ground-truth trajectories and means
    all_xt = []      # (N_TRAJ, N_TIME, 1024)
    all_mu = []      # (N_TRAJ, N_TIME, 1024)
    all_v_true = []  # (N_TRAJ, 1024) — true velocity x0 - eps
    all_v_pred = []  # (N_TRAJ, N_TIME, 1024) — model predicted velocity

    model.eval()
    with torch.no_grad():
        for i in range(N_TRAJ):
            x0 = x0_norm[i:i+1]  # (1,1,32,32)
            eps = eps_batch[i:i+1]
            v_true = (x0 - eps).flatten(1).cpu().numpy()[0]
            all_v_true.append(v_true)

            xt_list = []
            mu_list = []
            vp_list = []
            for t_val in ts:
                t_tensor = torch.full((1,), t_val, device=DEVICE)
                xt = (1 - t_val) * eps + t_val * x0
                mu = t_val * x0

                v_pred = model.net(xt, t_tensor)

                xt_list.append(xt.flatten(1).cpu().numpy()[0])
                mu_list.append(mu.flatten(1).cpu().numpy()[0])
                vp_list.append(v_pred.flatten(1).cpu().numpy()[0])

            all_xt.append(np.array(xt_list))
            all_mu.append(np.array(mu_list))
            all_v_pred.append(np.array(vp_list))

    all_xt = np.array(all_xt)      # (N_TRAJ, N_TIME, 1024)
    all_mu = np.array(all_mu)
    all_v_pred = np.array(all_v_pred)
    all_v_true = np.array(all_v_true)  # (N_TRAJ, 1024)

    # PCA on all points (xt + mu)
    all_pts = np.concatenate([
        all_xt.reshape(-1, 1024),
        all_mu.reshape(-1, 1024),
    ])
    pca = PCA(n_components=2)
    pca.fit(all_pts)

    xt_2d = pca.transform(all_xt.reshape(-1, 1024)).reshape(N_TRAJ, N_TIME, 2)
    mu_2d = pca.transform(all_mu.reshape(-1, 1024)).reshape(N_TRAJ, N_TIME, 2)

    # Project velocity vectors to PCA space (they are directions, use pca.transform on displacement)
    v_true_2d = np.array([pca.transform((all_v_true[i:i+1]))[0] for i in range(N_TRAJ)])
    v_pred_2d = np.array([
        [pca.transform(all_v_pred[i, j:j+1])[0] for j in range(N_TIME)]
        for i in range(N_TRAJ)
    ])

    # Plot range for sigma scaling
    all_2d = np.vstack([xt_2d.reshape(-1, 2), mu_2d.reshape(-1, 2)])
    pca_range = max(all_2d.max() - all_2d.min(), 1.0)

    # Colors per trajectory
    traj_colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']

    # ─── Figure ──────────────────────────────────────────────────
    fig = plt.figure(figsize=(24, 28))
    gs = fig.add_gridspec(3, 1, height_ratios=[4, 4, 1], hspace=0.25)

    # === Panel 1: Full geometry — trajectories + Gaussians + connections ===
    ax1 = fig.add_subplot(gs[0])

    for i in range(N_TRAJ):
        c = traj_colors[i]

        # Draw mean line (dashed)
        ax1.plot(mu_2d[i, :, 0], mu_2d[i, :, 1], '--', color=c, alpha=0.4, linewidth=1.5)

        # Draw sample trajectory (solid)
        ax1.plot(xt_2d[i, :, 0], xt_2d[i, :, 1], '-', color=c, alpha=0.9, linewidth=2.5)

        for j, t_val in enumerate(ts):
            mx, my = mu_2d[i, j]
            sx, sy = xt_2d[i, j]

            # Gaussian circle at mu, radius ~ (1-t)
            radius = (1 - t_val) * pca_range * 0.25
            if radius > 0.3:
                circle = plt.Circle((mx, my), radius, fill=True,
                                    facecolor=(*plt.cm.colors.to_rgb(c), 0.05),
                                    edgecolor=(*plt.cm.colors.to_rgb(c), 0.35),
                                    linestyle='--', linewidth=1.2)
                ax1.add_patch(circle)

            # Connection line mu_t -> x_t (the (1-t)*eps offset)
            ax1.plot([mx, sx], [my, sy], ':', color=c, alpha=0.5, linewidth=1)

            # mu marker
            ax1.scatter(mx, my, color=c, s=40, marker='+', zorder=4, linewidth=1.5, alpha=0.6)

            # x_t marker
            ax1.scatter(sx, sy, color=c, s=60, marker='o', zorder=5,
                        edgecolors='black', linewidth=0.8)

            # Label t value at select points
            if j == 0 or j == N_TIME - 1 or j == N_TIME // 2:
                ax1.annotate(f't={t_val:.1f}', (sx, sy), fontsize=7,
                             color=c, fontweight='bold',
                             xytext=(8, 8), textcoords='offset points',
                             bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                       edgecolor=c, alpha=0.8))

    # Legend
    legend1 = [
        Line2D([0], [0], color='gray', lw=2.5, linestyle='-',
               label='样本轨迹 x_t = (1-t)*eps + t*x0'),
        Line2D([0], [0], color='gray', lw=1.5, linestyle='--', alpha=0.5,
               label='均值轨迹 mu_t = t*x0'),
        Line2D([0], [0], color='gray', lw=1, linestyle=':', alpha=0.5,
               label='偏移连线 mu_t -> x_t = (1-t)*eps'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=8, markeredgecolor='black', label='采样点 x_t'),
        Line2D([0], [0], marker='+', color='gray', markersize=10,
               linestyle='None', markeredgewidth=2, label='均值 mu_t'),
    ]
    ax1.legend(handles=legend1, loc='upper left', fontsize=9, framealpha=0.9)
    ax1.set_xlabel("PCA Component 1", fontsize=12)
    ax1.set_ylabel("PCA Component 2", fontsize=12)
    ax1.set_title("Flow Matching 几何关系: 直线轨迹 + 均值线 + 收缩高斯分布",
                   fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.15)

    # === Panel 2: Velocity field — true v and model predicted v ===
    ax2 = fig.add_subplot(gs[1])

    for i in range(N_TRAJ):
        c = traj_colors[i]

        # Draw trajectory background
        ax2.plot(xt_2d[i, :, 0], xt_2d[i, :, 1], '-', color=c, alpha=0.3, linewidth=1.5)

        for j, t_val in enumerate(ts):
            sx, sy = xt_2d[i, j]
            ax2.scatter(sx, sy, color=c, s=40, marker='o', zorder=5,
                        edgecolors='black', linewidth=0.8)

            # Model predicted velocity (colored arrow)
            vx, vy = v_pred_2d[i, j]
            arrow_scale = 0.08
            ax2.annotate('', xy=(sx + vx * arrow_scale, sy + vy * arrow_scale),
                         xytext=(sx, sy),
                         arrowprops=dict(arrowstyle='->', color=c, lw=2, alpha=0.8))

        # True velocity (one gray arrow from start to end, for reference)
        s0x, s0y = xt_2d[i, 0]
        vtx, vty = v_true_2d[i]
        ax2.annotate('', xy=(s0x + vtx * arrow_scale, s0y + vty * arrow_scale),
                     xytext=(s0x, s0y),
                     arrowprops=dict(arrowstyle='->', color='black', lw=2.5, alpha=0.5))

    legend2 = [
        Line2D([0], [0], color='gray', lw=2, linestyle='-',
               label='模型预测速度 v_theta(x_t, t)'),
        Line2D([0], [0], color='black', lw=2.5, linestyle='-', alpha=0.5,
               label='真实速度 v = x0 - eps'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray',
               markersize=8, markeredgecolor='black', label='采样位置 x_t'),
    ]
    ax2.legend(handles=legend2, loc='upper left', fontsize=9, framealpha=0.9)
    ax2.set_xlabel("PCA Component 1", fontsize=12)
    ax2.set_ylabel("PCA Component 2", fontsize=12)
    ax2.set_title("速度场: 模型预测的 v_theta 沿轨迹方向 (应近似平行 = 直线路径)",
                   fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.15)

    # === Panel 3: Explanation ===
    ax3 = fig.add_subplot(gs[2])
    ax3.axis('off')
    explanation = (
        "【Flow Matching 几何关系详解】\n\n"
        "  核心公式:\n"
        "    x_t = (1-t)*eps + t*x0    — 样本轨迹: 从噪声 eps 到真实图片 x0 的直线\n"
        "    mu_t = t*x0               — 均值轨迹: 从原点 0 到 x0 的直线\n"
        "    x_t = mu_t + (1-t)*eps    — 两者关系: x_t 偏离均值的距离 = (1-t)*|eps|, 随 t 线性收缩\n"
        "    v = dx_t/dt = x0 - eps    — 速度: 恒定不变, 就是 eps 指向 x0 的方向\n\n"
        "  上图: 实线 = 样本轨迹, 虚线 = 均值轨迹, 点线 = 两者偏移 (1-t)*eps\n"
        "        虚线圆 = 以 mu_t 为中心的高斯分布, 半径 ~ (1-t), 随 t 收缩到 0\n"
        "        采样点 x_t 始终落在对应圆内, 且越来越靠近圆心\n\n"
        "  下图: 彩色箭头 = 模型预测的速度 v_theta(x_t, t), 黑色箭头 = 真实速度 v = x0 - eps\n"
        "        理想情况下所有箭头方向一致 (直线路径的切线处处相同)\n"
        "        这就是为什么 FM 用 50 步就够 — 路径是直线, 不需要小步修正"
    )
    ax3.text(0.02, 0.95, explanation, transform=ax3.transAxes,
             fontsize=10.5, verticalalignment='top', fontfamily='sans-serif',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0fff0',
                       edgecolor='seagreen', alpha=0.9))

    plt.savefig(os.path.join(OUT_DIR, "fm_geometry.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {OUT_DIR}/fm_geometry.png")


# ─── Plot: Individual per-image FM geometry ──────────────────────────

def plot_fm_individual(model):
    """
    Each image gets its own row with two columns:
    Left: trajectory + Gaussians + connections
    Right: velocity arrows along trajectory + inset images
    """

    N_TRAJ = 4
    N_TIME = 10
    ts = np.linspace(0, 1, N_TIME)

    x0_batch = pick_images(N_TRAJ)
    x0_norm = x0_batch * 2 - 1
    eps_batch = torch.randn_like(x0_norm)

    # Compute all data per trajectory
    traj_data = []
    model.eval()
    with torch.no_grad():
        for i in range(N_TRAJ):
            x0 = x0_norm[i:i+1]
            eps = eps_batch[i:i+1]
            v_true = (x0 - eps).flatten(1).cpu().numpy()[0]

            xt_list, mu_list, vp_list, img_list = [], [], [], []
            for t_val in ts:
                t_tensor = torch.full((1,), t_val, device=DEVICE)
                xt = (1 - t_val) * eps + t_val * x0
                mu = t_val * x0
                v_pred = model.net(xt, t_tensor)

                xt_list.append(xt.flatten(1).cpu().numpy()[0])
                mu_list.append(mu.flatten(1).cpu().numpy()[0])
                vp_list.append(v_pred.flatten(1).cpu().numpy()[0])
                img_list.append((xt[0] * 0.5 + 0.5).clamp(0, 1).squeeze().cpu().numpy())

            traj_data.append({
                'xt': np.array(xt_list),
                'mu': np.array(mu_list),
                'vp': np.array(vp_list),
                'v_true': v_true,
                'imgs': img_list,
                'label': int(x0_batch[i].sum() > 0),  # placeholder
            })

    # Fit one shared PCA across all trajectories
    all_pts = np.concatenate([d['xt'] for d in traj_data] + [d['mu'] for d in traj_data])
    pca = PCA(n_components=2)
    pca.fit(all_pts)

    traj_colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']

    fig, axes = plt.subplots(N_TRAJ, 2, figsize=(24, 6 * N_TRAJ))

    for i in range(N_TRAJ):
        d = traj_data[i]
        c = traj_colors[i]

        xt_2d = pca.transform(d['xt'])
        mu_2d = pca.transform(d['mu'])
        vp_2d = np.array([pca.transform(d['vp'][j:j+1])[0] for j in range(N_TIME)])
        vt_2d = pca.transform(d['v_true'].reshape(1, -1))[0]

        all_2d = np.vstack([xt_2d, mu_2d])
        pca_range = max(all_2d.max() - all_2d.min(), 1.0)

        # ── Left: geometry ──────────────────────────────────────
        ax_geo = axes[i, 0]

        # Mean line
        ax_geo.plot(mu_2d[:, 0], mu_2d[:, 1], '--', color=c, alpha=0.4, linewidth=1.5)
        # Sample trajectory
        ax_geo.plot(xt_2d[:, 0], xt_2d[:, 1], '-', color=c, alpha=0.9, linewidth=2.5)

        for j, t_val in enumerate(ts):
            mx, my = mu_2d[j]
            sx, sy = xt_2d[j]

            # Gaussian circle
            radius = (1 - t_val) * pca_range * 0.22
            if radius > 0.2:
                circle = plt.Circle((mx, my), radius, fill=True,
                                    facecolor=(*plt.cm.colors.to_rgb(c), 0.06),
                                    edgecolor=(*plt.cm.colors.to_rgb(c), 0.4),
                                    linestyle='--', linewidth=1.2)
                ax_geo.add_patch(circle)

            # Connection mu -> xt
            ax_geo.plot([mx, sx], [my, sy], ':', color=c, alpha=0.5, linewidth=1)

            # mu marker
            ax_geo.scatter(mx, my, color=c, s=50, marker='+', zorder=4, linewidth=1.8, alpha=0.6)

            # xt marker
            ax_geo.scatter(sx, sy, color=c, s=70, marker='o', zorder=5,
                           edgecolors='black', linewidth=0.8)

            # Label
            ax_geo.annotate(f't={t_val:.1f}', (sx, sy), fontsize=7,
                            color=c, fontweight='bold',
                            xytext=(6, 6), textcoords='offset points',
                            bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                      edgecolor=c, alpha=0.8))

        ax_geo.set_xlabel("PCA 1", fontsize=10)
        ax_geo.set_ylabel("PCA 2", fontsize=10)
        ax_geo.set_title(f"图片 {i+1}: 轨迹 + 高斯分布 + 偏移连线", fontsize=12, fontweight='bold')
        ax_geo.grid(True, alpha=0.15)

        # ── Right: velocity + inset images ──────────────────────
        ax_vel = axes[i, 1]

        # Trajectory background
        ax_vel.plot(xt_2d[:, 0], xt_2d[:, 1], '-', color=c, alpha=0.3, linewidth=1.5)

        arrow_scale = 0.08
        for j, t_val in enumerate(ts):
            sx, sy = xt_2d[j]
            ax_vel.scatter(sx, sy, color=c, s=50, marker='o', zorder=5,
                           edgecolors='black', linewidth=0.8)

            # Model predicted velocity
            vx, vy = vp_2d[j]
            ax_vel.annotate('', xy=(sx + vx * arrow_scale, sy + vy * arrow_scale),
                            xytext=(sx, sy),
                            arrowprops=dict(arrowstyle='->', color=c, lw=2, alpha=0.8))

        # True velocity arrow at start
        s0x, s0y = xt_2d[0]
        ax_vel.annotate('', xy=(s0x + vt_2d[0] * arrow_scale, s0y + vt_2d[1] * arrow_scale),
                        xytext=(s0x, s0y),
                        arrowprops=dict(arrowstyle='->', color='black', lw=2.5, alpha=0.5))

        # Inset images along bottom
        n_inset = min(5, N_TIME)
        inset_indices = np.linspace(0, N_TIME - 1, n_inset, dtype=int)
        for k, idx in enumerate(inset_indices):
            img_ax = ax_vel.inset_axes([0.02 + k * 0.19, 0.02, 0.16, 0.2],
                                       transform=ax_vel.transAxes)
            img_ax.imshow(d['imgs'][idx], cmap='gray', vmin=0, vmax=1)
            img_ax.axis('off')
            img_ax.set_title(f't={ts[idx]:.1f}', fontsize=7)

        ax_vel.set_xlabel("PCA 1", fontsize=10)
        ax_vel.set_ylabel("PCA 2", fontsize=10)
        ax_vel.set_title(f"图片 {i+1}: 速度场 v_theta + 图片变化", fontsize=12, fontweight='bold')
        ax_vel.grid(True, alpha=0.15)

    plt.suptitle("Flow Matching 逐图片可视化: 几何关系 (左) + 速度场与图片演变 (右)",
                 fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fm_individual.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {OUT_DIR}/fm_individual.png")


# ─── Main ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    model = get_model()
    model.eval()

    print("Plotting FM geometry...")
    plot_fm_geometry(model)

    print("Plotting FM individual...")
    plot_fm_individual(model)

    print("Done!")
