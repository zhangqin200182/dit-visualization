"""
DDPM trajectory visualization: forward (noising) and reverse (sampling) in PCA space.
Shows how images flow through a chain of Gaussian distributions.
"""

import os
import torch
import numpy as np
from sklearn.decomposition import PCA
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import LineCollection
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['PingFang HK', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

from models import DDPM

# ─── Config ──────────────────────────────────────────────────────────

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "outputs"
MODEL_PATH = os.path.join(OUT_DIR, "DDPM_model.pt")
N_TRAJECTORIES = 4
KEY_TIMESTEPS = [0, 200, 400, 600, 800, 999]
RECORD_EVERY = 5

os.makedirs(OUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}")


# ─── Data ────────────────────────────────────────────────────────────

transform = transforms.Compose([transforms.Pad(2), transforms.ToTensor()])
train_data = datasets.MNIST("./data", train=True, download=True, transform=transform)


# ─── Model ───────────────────────────────────────────────────────────

def get_model():
    model = DDPM(img_size=32, patch_size=4, embed_dim=128, depth=3, T=1000)
    if os.path.exists(MODEL_PATH):
        print(f"Loading model from {MODEL_PATH}")
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    else:
        print("No checkpoint found, training DDPM for 100 epochs...")
        model = model.to(DEVICE)
        loader = torch.utils.data.DataLoader(
            train_data, batch_size=256, shuffle=True, num_workers=0, drop_last=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        for epoch in range(1, 101):
            total = 0
            for x, _ in loader:
                x = x.to(DEVICE)
                loss = model.loss(x)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
            if epoch % 10 == 0:
                print(f"  Epoch {epoch}/100 — loss: {total/len(loader):.4f}")
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")
        return model
    return model.to(DEVICE)


# ─── Pick diverse source images ─────────────────────────────────────

def pick_images(n):
    """Pick one image per digit class for diverse trajectories."""
    images = []
    used_digits = set()
    for img, label in train_data:
        if label not in used_digits:
            images.append(img)
            used_digits.add(label)
        if len(images) >= n:
            break
    return torch.stack(images).to(DEVICE)


# ─── Forward trajectories (noising) ─────────────────────────────────

@torch.no_grad()
def compute_forward_trajectories(model, x0):
    """Compute x_t at recorded timesteps using the closed-form formula."""
    B = x0.shape[0]
    x0_norm = x0 * 2 - 1  # [0,1] → [-1,1]
    noise = torch.randn_like(x0_norm)  # fixed noise per image

    timesteps = list(range(0, model.T, RECORD_EVERY)) + [model.T - 1]
    timesteps = sorted(set(timesteps))

    trajectories = []  # (B, num_steps, 1024)
    images_at_key = {t: [] for t in KEY_TIMESTEPS}

    for t in timesteps:
        ab = model.alpha_bar[t]
        x_t = ab.sqrt() * x0_norm + (1 - ab).sqrt() * noise
        trajectories.append(x_t.flatten(1).cpu().numpy())
        if t in KEY_TIMESTEPS:
            images_at_key[t] = (x_t * 0.5 + 0.5).clamp(0, 1).cpu()

    trajectories = np.array(trajectories)  # (num_steps, B, 1024)
    trajectories = trajectories.transpose(1, 0, 2)  # (B, num_steps, 1024)
    return trajectories, timesteps, images_at_key


# ─── Reverse trajectories (sampling) ────────────────────────────────

@torch.no_grad()
def compute_reverse_trajectories(model, n):
    """Run the full DDPM sampling loop, recording intermediate states."""
    x = torch.randn(n, 1, 32, 32, device=DEVICE)

    timesteps_recorded = []
    trajectories = []
    images_at_key = {t: [] for t in KEY_TIMESTEPS}

    for t in reversed(range(model.T)):
        if t % RECORD_EVERY == 0 or t == model.T - 1:
            trajectories.append(x.flatten(1).cpu().numpy())
            timesteps_recorded.append(t)
        if t in KEY_TIMESTEPS:
            images_at_key[t] = (x * 0.5 + 0.5).clamp(0, 1).cpu()

        t_batch = torch.full((n,), t, device=DEVICE, dtype=torch.long)
        pred = model(x, t_batch, None)
        ab = model.alpha_bar[t]
        alpha = model.alphas[t]
        beta = model.betas[t]
        x = (1 / alpha.sqrt()) * (x - (beta / (1 - ab).sqrt()) * pred)
        if t > 0:
            x = x + beta.sqrt() * torch.randn_like(x)

    # t=0 final
    trajectories.append(x.flatten(1).cpu().numpy())
    timesteps_recorded.append(-1)
    images_at_key[0] = (x * 0.5 + 0.5).clamp(0, 1).cpu()

    # Reverse so that index 0 = t=999 (start), last = t=0 (end)
    trajectories = np.array(trajectories)  # (num_steps, B, 1024)
    trajectories = trajectories.transpose(1, 0, 2)  # (B, num_steps, 1024)
    return trajectories, timesteps_recorded, images_at_key


# ─── PCA + Plotting ─────────────────────────────────────────────────

def plot_trajectories(fwd_traj, rev_traj, fwd_imgs, rev_imgs, model):
    """Main visualization: 2D trajectory plot + image strips + annotations."""

    # Fit PCA on all trajectory points combined
    all_points = np.concatenate([
        fwd_traj.reshape(-1, fwd_traj.shape[-1]),
        rev_traj.reshape(-1, rev_traj.shape[-1]),
    ], axis=0)
    pca = PCA(n_components=2)
    pca.fit(all_points)

    B_fwd = fwd_traj.shape[0]
    B_rev = rev_traj.shape[0]
    fwd_2d = [pca.transform(fwd_traj[i]) for i in range(B_fwd)]
    rev_2d = [pca.transform(rev_traj[i]) for i in range(B_rev)]

    # ─── Figure layout ──────────────────────────────────────────
    fig = plt.figure(figsize=(20, 22))
    gs = fig.add_gridspec(4, 1, height_ratios=[4, 0.8, 0.8, 1.2], hspace=0.35)
    ax_main = fig.add_subplot(gs[0])
    ax_fwd_imgs = fig.add_subplot(gs[1])
    ax_rev_imgs = fig.add_subplot(gs[2])
    ax_text = fig.add_subplot(gs[3])

    # ─── Color schemes ──────────────────────────────────────────
    fwd_colors = ['#e74c3c', '#e67e22', '#27ae60', '#8e44ad'][:B_fwd]
    rev_colors = ['#2980b9', '#1abc9c', '#f39c12', '#c0392b'][:B_rev]

    # ─── Draw Gaussian ellipses FIRST (behind trajectories) ─────
    x0_flat = fwd_traj[0, 0]
    gauss_cmap = plt.cm.RdYlGn_r
    label_offsets = [(15, 15), (12, -18), (-20, 15), (15, -15), (-20, -15), (0, 18)]
    for idx, t in enumerate(KEY_TIMESTEPS):
        ab = model.alpha_bar[t].item()
        center_hd = np.sqrt(ab) * x0_flat
        center_2d = pca.transform(center_hd.reshape(1, -1))[0]
        radius = np.sqrt(1 - ab) * 15
        color = gauss_cmap(idx / (len(KEY_TIMESTEPS) - 1))
        circle = plt.Circle(center_2d, radius, fill=True, facecolor=(*color[:3], 0.06),
                            edgecolor=(*color[:3], 0.5), linestyle='--', linewidth=1.5)
        ax_main.add_patch(circle)
        ox, oy = label_offsets[idx % len(label_offsets)]
        ax_main.annotate(
            f't={t}\n$\\sqrt{{1-\\bar{{\\alpha}}}}$={np.sqrt(1-ab):.2f}',
            xy=center_2d, fontsize=8, color=color,
            ha='center', va='center', fontweight='bold',
            xytext=(ox, radius + oy), textcoords='offset points',
            arrowprops=dict(arrowstyle='->', color=color, lw=1, alpha=0.5),
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor=color, alpha=0.8))

    # ─── Draw forward trajectories (solid, with arrows) ─────────
    for i in range(B_fwd):
        pts = fwd_2d[i]
        # Gradient color along the path
        n_pts = len(pts)
        for j in range(n_pts - 1):
            alpha = 0.3 + 0.5 * (j / n_pts)
            ax_main.plot(pts[j:j+2, 0], pts[j:j+2, 1], '-',
                         color=fwd_colors[i], alpha=alpha, linewidth=2)
        # Start marker (image)
        ax_main.scatter(pts[0, 0], pts[0, 1], color=fwd_colors[i],
                        s=100, marker='o', zorder=5, edgecolors='black', linewidth=1.5)
        # End marker (noise)
        ax_main.scatter(pts[-1, 0], pts[-1, 1], color=fwd_colors[i],
                        s=60, marker='s', zorder=5, edgecolors='black', linewidth=1, alpha=0.6)
        # Arrow at midpoint
        mid = n_pts // 2
        dx = pts[mid+1, 0] - pts[mid, 0]
        dy = pts[mid+1, 1] - pts[mid, 1]
        ax_main.annotate('', xy=(pts[mid+1, 0], pts[mid+1, 1]),
                         xytext=(pts[mid, 0], pts[mid, 1]),
                         arrowprops=dict(arrowstyle='->', color=fwd_colors[i], lw=2))

    # ─── Draw reverse trajectories (dashed, with arrows) ────────
    for i in range(B_rev):
        pts = rev_2d[i]
        n_pts = len(pts)
        for j in range(n_pts - 1):
            alpha = 0.3 + 0.5 * (j / n_pts)
            ax_main.plot(pts[j:j+2, 0], pts[j:j+2, 1], '--',
                         color=rev_colors[i], alpha=alpha, linewidth=2)
        # Start marker (noise)
        ax_main.scatter(pts[0, 0], pts[0, 1], color=rev_colors[i],
                        s=60, marker='D', zorder=5, edgecolors='black', linewidth=1, alpha=0.6)
        # End marker (generated image)
        ax_main.scatter(pts[-1, 0], pts[-1, 1], color=rev_colors[i],
                        s=150, marker='*', zorder=5, edgecolors='black', linewidth=1.5)
        # Arrow at midpoint
        mid = n_pts // 2
        ax_main.annotate('', xy=(pts[mid+1, 0], pts[mid+1, 1]),
                         xytext=(pts[mid, 0], pts[mid, 1]),
                         arrowprops=dict(arrowstyle='->', color=rev_colors[i], lw=2))

    # ─── Legend ──────────────────────────────────────────────────
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='gray', lw=2, linestyle='-', label='Forward (加噪: 图片 → 噪声)'),
        Line2D([0], [0], color='gray', lw=2, linestyle='--', label='Reverse (采样: 噪声 → 图片)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10,
               markeredgecolor='black', label='起点: 真实图片'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='gray', markersize=14,
               markeredgecolor='black', label='终点: 生成图片'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=8,
               markeredgecolor='black', alpha=0.6, label='噪声端'),
        plt.Circle((0, 0), 0.1, fill=False, edgecolor='gray', linestyle='--',
                   label='高斯分布 q(x_t|x_0)'),
    ]
    ax_main.legend(handles=legend_elements, loc='upper left', fontsize=10,
                   framealpha=0.9, edgecolor='gray')

    ax_main.set_xlabel("PCA Component 1", fontsize=13)
    ax_main.set_ylabel("PCA Component 2", fontsize=13)
    ax_main.set_title("DDPM: 前向加噪与反向采样的轨迹 (PCA 2D 投影)", fontsize=16, fontweight='bold')
    ax_main.grid(True, alpha=0.15)

    # ─── Image strips ────────────────────────────────────────────
    def draw_image_strip(ax, images_dict, timesteps, title, reverse_order=False):
        ts = sorted(timesteps)
        if reverse_order:
            ts = ts[::-1]
        n_imgs = len(ts)
        for idx, t in enumerate(ts):
            if t in images_dict and len(images_dict[t]) > 0:
                img = images_dict[t][0]
                img_np = img.squeeze().numpy()
                left = idx / n_imgs
                width = 1.0 / n_imgs
                ax_inset = ax.inset_axes([left + 0.01, 0.05, width - 0.02, 0.75])
                ax_inset.imshow(img_np, cmap='gray', vmin=0, vmax=1)
                ax_inset.set_title(f't={t}', fontsize=10, fontweight='bold')
                ax_inset.axis('off')
        # Arrow across the strip
        ax.annotate('', xy=(0.95, 0.5), xytext=(0.05, 0.5),
                    arrowprops=dict(arrowstyle='->', color='gray', lw=2, alpha=0.3),
                    xycoords='axes fraction')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title(title, fontsize=13, fontweight='bold', loc='left')

    draw_image_strip(ax_fwd_imgs, fwd_imgs, KEY_TIMESTEPS,
                     "前向 (加噪): 真实图片 → 纯噪声")
    draw_image_strip(ax_rev_imgs, rev_imgs, KEY_TIMESTEPS,
                     "反向 (采样): 纯噪声 → 生成图片", reverse_order=True)

    # ─── Explanation text panel ──────────────────────────────────
    ax_text.axis('off')
    explanation = (
        "【图解说明】\n\n"
        "上图展示了 DDPM 在高维空间中的运动轨迹，经 PCA 降维到 2D 后的投影。\n\n"
        "● 实线 (Forward / 前向加噪):\n"
        "  每条实线代表一张真实图片的加噪过程。随着时间步 t 增大，图片信号被逐渐淹没在噪声中。\n"
        "  数学公式: x(t) = sqrt(alpha_bar(t)) * x(0) + sqrt(1-alpha_bar(t)) * noise\n"
        "  轨迹从数据区域 (图片聚集处) 收缩到原点附近 (标准高斯噪声区域)。\n\n"
        "● 虚线 (Reverse / 反向采样):\n"
        "  每条虚线代表一次从纯噪声生成图片的过程。模型从 N(0,1) 出发，\n"
        "  逐步预测并去除噪声 (共 1000 步)，最终生成一张清晰的数字图片。\n\n"
        "● 虚线圆圈 (高斯分布):\n"
        "  每个圆圈代表时间步 t 对应的条件分布 q(x(t)|x(0)) 的范围。\n"
        "  圆心 = sqrt(alpha_bar(t)) * x(0) (信号残余), 半径与 sqrt(1-alpha_bar(t)) 成正比 (噪声量)。\n"
        "  随着 t 增大: 圆心向原点移动 (信号消失)，半径增大 (噪声增强)，\n"
        "  最终 t=999 时分布接近标准高斯 N(0,1)。"
    )
    ax_text.text(0.02, 0.95, explanation, transform=ax_text.transAxes,
                 fontsize=10, verticalalignment='top', fontfamily='sans-serif',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow',
                           edgecolor='gray', alpha=0.9))

    plt.savefig(os.path.join(OUT_DIR, "ddpm_trajectory.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {OUT_DIR}/ddpm_trajectory.png")


# ─── Plot V2: All images' Gaussian circles in one figure ────────────

def plot_all_gaussians(fwd_traj, rev_traj, fwd_imgs, rev_imgs, model):
    """Each image gets its own color for both trajectory and Gaussian circles."""

    all_points = np.concatenate([
        fwd_traj.reshape(-1, fwd_traj.shape[-1]),
        rev_traj.reshape(-1, rev_traj.shape[-1]),
    ], axis=0)
    pca = PCA(n_components=2)
    pca.fit(all_points)

    B_fwd = fwd_traj.shape[0]
    B_rev = rev_traj.shape[0]
    fwd_2d = [pca.transform(fwd_traj[i]) for i in range(B_fwd)]
    rev_2d = [pca.transform(rev_traj[i]) for i in range(B_rev)]

    fig, ax = plt.subplots(figsize=(18, 14))

    colors = ['#e74c3c', '#2980b9', '#27ae60', '#8e44ad'][:B_fwd]
    gauss_ts = [0, 400, 800, 999]

    # Gaussian circles for EACH forward image
    for i in range(B_fwd):
        x0_flat = fwd_traj[i, 0]
        for t in gauss_ts:
            ab = model.alpha_bar[t].item()
            center_hd = np.sqrt(ab) * x0_flat
            center_2d = pca.transform(center_hd.reshape(1, -1))[0]
            radius = np.sqrt(1 - ab) * 15
            alpha_fill = 0.03 if t < 800 else 0.02
            circle = plt.Circle(center_2d, radius, fill=True,
                                facecolor=(*plt.matplotlib.colors.to_rgb(colors[i]), alpha_fill),
                                edgecolor=colors[i], linestyle='--', linewidth=1.2, alpha=0.4)
            ax.add_patch(circle)
            if i == 0:
                ax.annotate(f't={t}', xy=(center_2d[0], center_2d[1] + radius),
                            fontsize=8, color='gray', ha='center', va='bottom', fontweight='bold')

    # Forward trajectories
    for i in range(B_fwd):
        pts = fwd_2d[i]
        ax.plot(pts[:, 0], pts[:, 1], '-', color=colors[i], alpha=0.8, linewidth=2,
                label=f'图片 #{i+1} 加噪')
        ax.scatter(pts[0, 0], pts[0, 1], color=colors[i], s=100, marker='o',
                   zorder=5, edgecolors='black', linewidth=1.5)
        ax.scatter(pts[-1, 0], pts[-1, 1], color=colors[i], s=50, marker='s',
                   zorder=5, edgecolors='black', linewidth=1, alpha=0.5)
        mid = len(pts) // 2
        ax.annotate('', xy=(pts[mid+1, 0], pts[mid+1, 1]),
                     xytext=(pts[mid, 0], pts[mid, 1]),
                     arrowprops=dict(arrowstyle='->', color=colors[i], lw=2))

    # Reverse trajectories (lighter, dashed)
    rev_colors_light = ['#85c1e9', '#76d7c4', '#f9e79f', '#d2b4de'][:B_rev]
    for i in range(B_rev):
        pts = rev_2d[i]
        ax.plot(pts[:, 0], pts[:, 1], '--', color=rev_colors_light[i], alpha=0.6, linewidth=1.5,
                label=f'采样 #{i+1}' if i < 2 else None)
        ax.scatter(pts[-1, 0], pts[-1, 1], color=rev_colors_light[i], s=120, marker='*',
                   zorder=5, edgecolors='black', linewidth=1.5)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='gray', lw=2, linestyle='-', label='前向加噪轨迹'),
        Line2D([0], [0], color='gray', lw=2, linestyle='--', label='反向采样轨迹'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10,
               markeredgecolor='black', label='真实图片'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='gray', markersize=14,
               markeredgecolor='black', label='生成图片'),
    ]
    for i in range(B_fwd):
        legend_elements.append(
            plt.Circle((0, 0), 0.1, fill=False, edgecolor=colors[i], linestyle='--',
                       label=f'图片 #{i+1} 的高斯分布'))
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9)

    ax.set_xlabel("PCA Component 1", fontsize=13)
    ax.set_ylabel("PCA Component 2", fontsize=13)
    ax.set_title("DDPM: 每张图片各自的高斯分布演化 (同色 = 同一张图片)", fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.15)

    plt.savefig(os.path.join(OUT_DIR, "ddpm_trajectory_all_gauss.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {OUT_DIR}/ddpm_trajectory_all_gauss.png")


# ─── Plot V3: One figure per image ──────────────────────────────────

def plot_individual(fwd_traj, rev_traj, fwd_imgs, rev_imgs, model):
    """Each forward image gets its own subplot with trajectory + Gaussian circles + image strip."""

    all_points = np.concatenate([
        fwd_traj.reshape(-1, fwd_traj.shape[-1]),
        rev_traj.reshape(-1, rev_traj.shape[-1]),
    ], axis=0)
    pca = PCA(n_components=2)
    pca.fit(all_points)

    B_fwd = fwd_traj.shape[0]
    colors = ['#e74c3c', '#2980b9', '#27ae60', '#8e44ad'][:B_fwd]
    gauss_ts = [0, 200, 400, 600, 800, 999]
    gauss_cmap = plt.cm.YlOrRd

    fig = plt.figure(figsize=(20, 6 * B_fwd))
    outer_gs = fig.add_gridspec(B_fwd, 1, hspace=0.4)

    for i in range(B_fwd):
        inner_gs = outer_gs[i].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.25)
        ax_traj = fig.add_subplot(inner_gs[0])
        ax_imgs = fig.add_subplot(inner_gs[1])

        pts_fwd = pca.transform(fwd_traj[i])
        x0_flat = fwd_traj[i, 0]

        # Gaussian circles
        for idx, t in enumerate(gauss_ts):
            ab = model.alpha_bar[t].item()
            center_hd = np.sqrt(ab) * x0_flat
            center_2d = pca.transform(center_hd.reshape(1, -1))[0]
            radius = np.sqrt(1 - ab) * 15
            frac = idx / max(len(gauss_ts) - 1, 1)
            gc = gauss_cmap(0.2 + 0.7 * frac)
            circle = plt.Circle(center_2d, radius, fill=True,
                                facecolor=(*gc[:3], 0.06),
                                edgecolor=(*gc[:3], 0.6), linestyle='--', linewidth=1.5)
            ax_traj.add_patch(circle)
            ax_traj.annotate(f't={t}', xy=(center_2d[0], center_2d[1] + radius + 0.5),
                             fontsize=9, color=gc, ha='center', fontweight='bold',
                             bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                                       edgecolor=gc, alpha=0.8))

        # Forward trajectory
        n_pts = len(pts_fwd)
        for j in range(n_pts - 1):
            alpha = 0.3 + 0.6 * (j / n_pts)
            ax_traj.plot(pts_fwd[j:j+2, 0], pts_fwd[j:j+2, 1], '-',
                         color=colors[i], alpha=alpha, linewidth=2.5)
        ax_traj.scatter(pts_fwd[0, 0], pts_fwd[0, 1], color=colors[i],
                        s=120, marker='o', zorder=5, edgecolors='black', linewidth=2)
        ax_traj.scatter(pts_fwd[-1, 0], pts_fwd[-1, 1], color=colors[i],
                        s=60, marker='s', zorder=5, edgecolors='black', linewidth=1, alpha=0.5)
        mid = n_pts // 2
        ax_traj.annotate('', xy=(pts_fwd[mid+1, 0], pts_fwd[mid+1, 1]),
                         xytext=(pts_fwd[mid, 0], pts_fwd[mid, 1]),
                         arrowprops=dict(arrowstyle='->', color=colors[i], lw=2.5))

        # Mark key timestep points on trajectory
        fwd_timesteps = list(range(0, model.T, RECORD_EVERY)) + [model.T - 1]
        fwd_timesteps = sorted(set(fwd_timesteps))
        for idx_t, t in enumerate(fwd_timesteps):
            if t in gauss_ts and t > 0:
                ax_traj.scatter(pts_fwd[idx_t, 0], pts_fwd[idx_t, 1],
                                color=colors[i], s=30, marker='|', zorder=4, alpha=0.6)

        ax_traj.set_xlabel("PCA Component 1", fontsize=11)
        ax_traj.set_ylabel("PCA Component 2", fontsize=11)
        ax_traj.set_title(f"图片 #{i+1}: 前向加噪轨迹与高斯分布演化", fontsize=14, fontweight='bold')
        ax_traj.grid(True, alpha=0.15)

        from matplotlib.lines import Line2D
        leg = [
            Line2D([0], [0], color=colors[i], lw=2.5, label='加噪轨迹'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor=colors[i], markersize=10,
                   markeredgecolor='black', label='x(0): 原图'),
            Line2D([0], [0], marker='s', color='w', markerfacecolor=colors[i], markersize=7,
                   markeredgecolor='black', alpha=0.5, label='x(T): 噪声'),
        ]
        ax_traj.legend(handles=leg, loc='upper right', fontsize=9, framealpha=0.9)

        # Image strip for this trajectory
        ts = sorted(KEY_TIMESTEPS)
        n_imgs = len(ts)
        for idx, t in enumerate(ts):
            if t in fwd_imgs and len(fwd_imgs[t]) > 0:
                img = fwd_imgs[t][i] if fwd_imgs[t].shape[0] > i else fwd_imgs[t][0]
                img_np = img.squeeze().numpy()
                left = idx / n_imgs
                width = 1.0 / n_imgs
                ax_inset = ax_imgs.inset_axes([left + 0.01, 0.05, width - 0.02, 0.75])
                ax_inset.imshow(img_np, cmap='gray', vmin=0, vmax=1)
                ax_inset.set_title(f't={t}', fontsize=9, fontweight='bold')
                ax_inset.axis('off')
        ax_imgs.annotate('', xy=(0.95, 0.5), xytext=(0.05, 0.5),
                         arrowprops=dict(arrowstyle='->', color='gray', lw=2, alpha=0.3),
                         xycoords='axes fraction')
        ax_imgs.set_xlim(0, 1)
        ax_imgs.set_ylim(0, 1)
        ax_imgs.axis('off')
        ax_imgs.set_title(f"图片 #{i+1} 加噪过程", fontsize=11, fontweight='bold', loc='left')

    plt.savefig(os.path.join(OUT_DIR, "ddpm_trajectory_individual.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {OUT_DIR}/ddpm_trajectory_individual.png")


# ─── Plot V4: Markov chain visualization ────────────────────────────

@torch.no_grad()
def compute_markov_forward(model, x0, steps_to_show):
    """Single-step Markov forward: x_{t} -> x_{t+1}, not the closed-form shortcut."""
    x0_norm = x0 * 2 - 1
    states = {0: x0_norm.cpu()}
    x = x0_norm.clone()
    for t in range(model.T):
        beta = model.betas[t]
        noise = torch.randn_like(x)
        x = (1 - beta).sqrt() * x + beta.sqrt() * noise
        if (t + 1) in steps_to_show:
            states[t + 1] = x.cpu()
    return states


@torch.no_grad()
def compute_markov_reverse(model, n, steps_to_show):
    """Single-step Markov reverse: x_{t} -> x_{t-1}, recording states."""
    x = torch.randn(n, 1, 32, 32, device=DEVICE)
    states = {model.T: x.cpu()}
    for t in reversed(range(model.T)):
        t_batch = torch.full((n,), t, device=DEVICE, dtype=torch.long)
        pred = model(x, t_batch, None)
        ab = model.alpha_bar[t]
        alpha = model.alphas[t]
        beta = model.betas[t]
        x = (1 / alpha.sqrt()) * (x - (beta / (1 - ab).sqrt()) * pred)
        if t > 0:
            x = x + beta.sqrt() * torch.randn_like(x)
        if t in steps_to_show:
            states[t] = x.cpu()
    states[0] = x.cpu()
    return states


def plot_markov_chain(model):
    """Visualize the Markov chain structure: each step only depends on the previous one."""

    # Use fewer, evenly-spaced steps so the chain structure is clear
    chain_steps = [0, 100, 200, 350, 500, 700, 999]
    n_steps = len(chain_steps)

    # Pick one image
    img, _ = train_data[0]
    x0 = img.unsqueeze(0).to(DEVICE)

    print("  Computing Markov forward chain...")
    fwd_states = compute_markov_forward(model, x0, set(chain_steps))
    print("  Computing Markov reverse chain...")
    rev_states = compute_markov_reverse(model, 1, set(chain_steps))

    # ─── Layout ──────────────────────────────────────────────────
    fig = plt.figure(figsize=(22, 18))
    gs = fig.add_gridspec(5, 1, height_ratios=[1.6, 0.4, 1.6, 0.4, 1.5], hspace=0.4)

    # Row 1: Forward Markov chain (images + arrows + Gaussians)
    ax_fwd = fig.add_subplot(gs[0])
    ax_fwd_label = fig.add_subplot(gs[1])

    # Row 2: Reverse Markov chain
    ax_rev = fig.add_subplot(gs[2])
    ax_rev_label = fig.add_subplot(gs[3])

    # Row 3: Explanation
    ax_text = fig.add_subplot(gs[4])

    def draw_markov_row(ax, ax_label, states, steps, title, is_forward=True):
        ax.set_xlim(-0.5, n_steps - 0.5)
        ax.set_ylim(-1.5, 1.5)
        ax.axis('off')
        ax.set_title(title, fontsize=15, fontweight='bold', pad=15)

        ax_label.set_xlim(-0.5, n_steps - 0.5)
        ax_label.set_ylim(0, 1)
        ax_label.axis('off')

        ordered_steps = steps if is_forward else steps[::-1]

        for idx, t in enumerate(ordered_steps):
            if t not in states:
                continue
            img_tensor = states[t][0]
            img_display = (img_tensor * 0.5 + 0.5).clamp(0, 1).squeeze().numpy()

            # Draw image
            img_ax = ax.inset_axes([(idx) / n_steps + 0.02, 0.15, 0.85 / n_steps, 0.7])
            img_ax.imshow(img_display, cmap='gray', vmin=0, vmax=1)
            img_ax.axis('off')

            # Gaussian indicator: circle around image, sized by noise level
            ab = model.alpha_bar[t].item() if t < model.T else 0.0
            noise_level = np.sqrt(1 - ab) if t > 0 else 0.0

            border_color = plt.cm.RdYlGn_r(t / 999)
            for spine in img_ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2 + noise_level * 3)
                spine.set_visible(True)

            # Labels below
            if is_forward:
                ab_val = model.alpha_bar[t].item() if t < model.T else 0.0
                label_text = f"t={t}\n" + r"$\bar{\alpha}$" + f"={ab_val:.3f}"
            else:
                real_t = steps[n_steps - 1 - idx]
                ab_val = model.alpha_bar[real_t].item() if real_t < model.T else 0.0
                label_text = f"t={real_t}\n" + r"$\bar{\alpha}$" + f"={ab_val:.3f}"
            ax_label.text((idx + 0.5) / n_steps, 0.5, label_text,
                          ha='center', va='center', fontsize=9,
                          bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                                    edgecolor='gray', alpha=0.8))

            # Arrow to next state
            if idx < n_steps - 1:
                arrow_x_start = (idx + 0.85) / n_steps
                arrow_x_end = (idx + 1.05) / n_steps
                ax.annotate('',
                    xy=(arrow_x_end, 0.5), xytext=(arrow_x_start, 0.5),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color='#555555', lw=2.5,
                                    connectionstyle='arc3,rad=0'))

                # Transition label
                if is_forward:
                    t_cur = ordered_steps[idx]
                    t_next = ordered_steps[idx + 1]
                    mid_x = (arrow_x_start + arrow_x_end) / 2
                    ax.text(mid_x, 0.62, "q(x_t|x_{t-1})",
                            transform=ax.transAxes, fontsize=7, ha='center', va='bottom',
                            color='#888888', style='italic')
                else:
                    mid_x = (arrow_x_start + arrow_x_end) / 2
                    ax.text(mid_x, 0.62, "p(x_{t-1}|x_t)",
                            transform=ax.transAxes, fontsize=7, ha='center', va='bottom',
                            color='#888888', style='italic')

    draw_markov_row(ax_fwd, ax_fwd_label, fwd_states, chain_steps,
                    "前向马尔科夫链 (加噪): q(x_t | x_{t-1}) — 每一步只依赖上一步的状态",
                    is_forward=True)
    draw_markov_row(ax_rev, ax_rev_label, rev_states, chain_steps,
                    "反向马尔科夫链 (去噪): p(x_{t-1} | x_t) — 模型学习的逆过程",
                    is_forward=False)

    # Explanation
    ax_text.axis('off')
    explanation = (
        "【马尔科夫链结构】\n\n"
        "DDPM 的核心是两条方向相反的马尔科夫链:\n\n"
        "● 前向链 (上): 从真实图片出发，每一步加入少量高斯噪声。\n"
        "  转移概率: q(x_t | x_{t-1}) = N(x_t; sqrt(1-beta_t) * x_{t-1}, beta_t * I)\n"
        "  关键性质: 马尔科夫性 — x_t 的分布只取决于 x_{t-1}，与更早的状态无关。\n"
        "  图片边框颜色/粗细代表噪声程度: 绿=低噪声, 红=高噪声。\n\n"
        "● 反向链 (下): 从纯噪声出发，模型学习逐步去噪。\n"
        "  转移概率: p(x_{t-1} | x_t) = N(x_{t-1}; mu_theta(x_t, t), sigma_t^2 * I)\n"
        "  模型通过预测噪声来估计每一步的去噪方向。这也是马尔科夫过程 — 只看当前状态 x_t。\n\n"
        "● alpha_bar 值展示了信号保留量: t=0 时接近 1 (几乎全是信号)，t=999 时接近 0 (几乎全是噪声)。"
    )
    ax_text.text(0.02, 0.95, explanation, transform=ax_text.transAxes,
                 fontsize=10.5, verticalalignment='top', fontfamily='sans-serif',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0f8ff',
                           edgecolor='steelblue', alpha=0.9))

    plt.savefig(os.path.join(OUT_DIR, "ddpm_markov_chain.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {OUT_DIR}/ddpm_markov_chain.png")


# ─── Plot V5: Markov step-by-step in PCA space ─────────────────────

def plot_markov_pca(model):
    """
    Show the step-by-step Markov process in PCA space:
    Gaussian distribution → sample a point → shift mean → new Gaussian → sample → ...

    Between two shown timesteps a and b, the conditional distribution is:
      q(x_b | x_a) = N( sqrt(ab_b/ab_a) * x_a,  (1 - ab_b/ab_a) * I )
    where ab = alpha_bar (cumulative product of 1-beta).
    """

    img, _ = train_data[0]
    x0 = img.unsqueeze(0).to(DEVICE)
    x0_norm = x0 * 2 - 1

    show_steps = [0, 50, 150, 300, 500, 700, 850, 999]
    n_show = len(show_steps)

    # Pre-compute alpha_bar at each show_step (step 0 = original, ab=1.0)
    ab_at = []
    for s in show_steps:
        if s == 0:
            ab_at.append(1.0)
        else:
            ab_at.append(model.alpha_bar[s - 1].item())

    # Conditional sigma between consecutive show_steps
    segment_sigmas = [0.0]  # no sigma for the first point
    for i in range(1, n_show):
        ratio = ab_at[i] / ab_at[i - 1]
        segment_sigmas.append(max(0, 1 - ratio) ** 0.5)

    # ─── Forward: use closed-form conditional between show_steps ──
    fwd_mus = []
    fwd_samples = []
    recorded_x = {}

    x = x0_norm.clone()
    fwd_samples.append(x.flatten(1).cpu().numpy()[0])
    fwd_mus.append(x.flatten(1).cpu().numpy()[0])
    recorded_x[0] = x.clone()

    for i in range(1, n_show):
        ratio = ab_at[i] / ab_at[i - 1]
        scale = ratio ** 0.5
        sigma = segment_sigmas[i]
        mu = scale * x
        noise = torch.randn_like(x)
        x = mu + sigma * noise
        fwd_mus.append(mu.flatten(1).cpu().numpy()[0])
        fwd_samples.append(x.flatten(1).cpu().numpy()[0])
        recorded_x[show_steps[i]] = x.clone()

    # ─── Reverse: step-by-step model inference, record at show_steps ──
    rev_mus = []
    rev_samples = []
    rev_sigmas = []

    with torch.no_grad():
        x = torch.randn(1, 1, 32, 32, device=DEVICE)
        rev_samples.append(x.flatten(1).cpu().numpy()[0])
        rev_mus.append(x.flatten(1).cpu().numpy()[0])
        rev_sigmas.append(0.0)

        rev_recorded_x = {model.T: x.clone()}
        # For reverse, track the cumulative sigma between shown steps
        # show_steps reversed: 999, 850, 700, 500, 300, 150, 50, 0
        rev_show_set = set(show_steps)
        rev_seg_var = 0.0  # accumulate variance between shown steps

        for t in reversed(range(model.T)):
            t_batch = torch.full((1,), t, device=DEVICE, dtype=torch.long)
            pred = model(x, t_batch, None)
            ab = model.alpha_bar[t]
            alpha = model.alphas[t]
            beta = model.betas[t]
            mu = (1 / alpha.sqrt()) * (x - (beta / (1 - ab).sqrt()) * pred)
            if t > 0:
                noise = torch.randn_like(x)
                x = mu + beta.sqrt() * noise
                rev_seg_var += beta.item()
            else:
                x = mu
            if t in rev_show_set:
                rev_mus.append(mu.flatten(1).cpu().numpy()[0])
                rev_samples.append(x.flatten(1).cpu().numpy()[0])
                rev_sigmas.append(rev_seg_var ** 0.5)
                rev_recorded_x[t] = x.clone()
                rev_seg_var = 0.0

    # ─── PCA on all points ───────────────────────────────────────
    all_pts = np.array(fwd_mus + fwd_samples + rev_mus + rev_samples)
    pca = PCA(n_components=2)
    pca.fit(all_pts)

    fwd_mus_2d = pca.transform(np.array(fwd_mus))
    fwd_samp_2d = pca.transform(np.array(fwd_samples))
    rev_mus_2d = pca.transform(np.array(rev_mus))
    rev_samp_2d = pca.transform(np.array(rev_samples))

    # Scale factor: map sigma from pixel-space to PCA-space units
    # Use the PCA range to calibrate
    all_2d = np.vstack([fwd_mus_2d, fwd_samp_2d, rev_mus_2d, rev_samp_2d])
    pca_range = max(all_2d.max() - all_2d.min(), 1.0)
    sigma_scale = pca_range * 0.6

    # ─── Figure: 2 rows (forward, reverse) + explanation ─────────
    fig = plt.figure(figsize=(22, 24))
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 3, 1.2], hspace=0.3)
    ax_fwd = fig.add_subplot(gs[0])
    ax_rev = fig.add_subplot(gs[1])
    ax_text = fig.add_subplot(gs[2])

    # ─── Draw forward Markov steps ───────────────────────────────
    fwd_labels = [f't={t}' for t in show_steps]
    cmap_fwd = plt.cm.Reds

    for i in range(n_show):
        frac = i / max(n_show - 1, 1)
        color = cmap_fwd(0.3 + 0.6 * frac)

        sx, sy = fwd_samp_2d[i]
        mx, my = fwd_mus_2d[i]

        # Gaussian circle: radius = cumulative segment sigma
        if i > 0 and segment_sigmas[i] > 0:
            radius = segment_sigmas[i] * sigma_scale
            circle = plt.Circle((mx, my), radius, fill=True,
                                facecolor=(*color[:3], 0.08),
                                edgecolor=(*color[:3], 0.5), linestyle='--', linewidth=1.5)
            ax_fwd.add_patch(circle)
            ax_fwd.scatter(mx, my, color=color, s=60, marker='+', zorder=4, linewidth=2)

        ax_fwd.scatter(sx, sy, color=color, s=80, marker='o', zorder=5,
                       edgecolors='black', linewidth=1)

        ax_fwd.annotate(fwd_labels[i], (sx, sy), fontsize=8, fontweight='bold',
                        color=color, ha='left', va='bottom',
                        xytext=(6, 6), textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                                  edgecolor=color, alpha=0.8))

        if i > 0:
            prev_sx, prev_sy = fwd_samp_2d[i - 1]
            ax_fwd.annotate('', xy=(mx, my), xytext=(prev_sx, prev_sy),
                            arrowprops=dict(arrowstyle='->', color='gray',
                                            lw=1.5, linestyle='-', alpha=0.6))
            if abs(sx - mx) > 0.3 or abs(sy - my) > 0.3:
                ax_fwd.annotate('', xy=(sx, sy), xytext=(mx, my),
                                arrowprops=dict(arrowstyle='->', color=color,
                                                lw=1.5, linestyle='--', alpha=0.8))

    # Add small inset images
    for idx, t in enumerate(show_steps):
        if t in recorded_x:
            img_display = (recorded_x[t][0] * 0.5 + 0.5).clamp(0, 1).squeeze().cpu().numpy()
            img_ax = ax_fwd.inset_axes([0.01 + idx * 0.12, 0.01, 0.1, 0.15],
                                       transform=ax_fwd.transAxes)
            img_ax.imshow(img_display, cmap='gray', vmin=0, vmax=1)
            img_ax.axis('off')
            img_ax.set_title(f't={t}', fontsize=7)

    from matplotlib.lines import Line2D
    legend_fwd = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='indianred', markersize=8,
               markeredgecolor='black', label='采样点 x_t (从高斯中抽样)'),
        Line2D([0], [0], marker='+', color='indianred', markersize=10, linestyle='None',
               markeredgewidth=2, label='均值 mu (缩放后的上一步状态)'),
        Line2D([0], [0], color='gray', lw=1.5, linestyle='-', alpha=0.6,
               label='均值偏移: x_{t-1} -> mu_t (确定性缩放)'),
        Line2D([0], [0], color='indianred', lw=1.5, linestyle='--', alpha=0.8,
               label='噪声采样: mu_t -> x_t (随机性)'),
    ]
    ax_fwd.legend(handles=legend_fwd, loc='upper left', fontsize=9, framealpha=0.9)
    ax_fwd.set_xlabel("PCA Component 1", fontsize=12)
    ax_fwd.set_ylabel("PCA Component 2", fontsize=12)
    ax_fwd.set_title("前向马尔科夫过程: 高斯分布 -> 采样 -> 均值偏移 -> 新高斯分布 -> ...",
                      fontsize=14, fontweight='bold')
    ax_fwd.grid(True, alpha=0.15)

    # ─── Draw reverse Markov steps ───────────────────────────────
    rev_show = list(reversed(show_steps))
    rev_labels = ['t=T (noise)'] + [f't={t}' for t in rev_show]
    cmap_rev = plt.cm.Blues

    for i in range(len(rev_samples)):
        frac = i / max(len(rev_samples) - 1, 1)
        color = cmap_rev(0.3 + 0.6 * frac)

        sx, sy = rev_samp_2d[i]
        mx, my = rev_mus_2d[i]

        if i > 0 and rev_sigmas[i] > 0:
            radius = rev_sigmas[i] * sigma_scale
            circle = plt.Circle((mx, my), radius, fill=True,
                                facecolor=(*color[:3], 0.08),
                                edgecolor=(*color[:3], 0.5), linestyle='--', linewidth=1.5)
            ax_rev.add_patch(circle)
            ax_rev.scatter(mx, my, color=color, s=60, marker='+', zorder=4, linewidth=2)

        ax_rev.scatter(sx, sy, color=color, s=80, marker='o', zorder=5,
                       edgecolors='black', linewidth=1)

        label = rev_labels[i] if i < len(rev_labels) else ''
        ax_rev.annotate(label, (sx, sy), fontsize=8, fontweight='bold',
                        color=color, ha='left', va='bottom',
                        xytext=(6, 6), textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                                  edgecolor=color, alpha=0.8))

        if i > 0:
            prev_sx, prev_sy = rev_samp_2d[i - 1]
            ax_rev.annotate('', xy=(mx, my), xytext=(prev_sx, prev_sy),
                            arrowprops=dict(arrowstyle='->', color='gray',
                                            lw=1.5, linestyle='-', alpha=0.6))
            if abs(sx - mx) > 0.3 or abs(sy - my) > 0.3:
                ax_rev.annotate('', xy=(sx, sy), xytext=(mx, my),
                                arrowprops=dict(arrowstyle='->', color=color,
                                                lw=1.5, linestyle='--', alpha=0.8))

    legend_rev = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='steelblue', markersize=8,
               markeredgecolor='black', label='采样点 x_{t-1} (从高斯中抽样)'),
        Line2D([0], [0], marker='+', color='steelblue', markersize=10, linestyle='None',
               markeredgewidth=2, label='均值 mu = 模型预测的去噪中心'),
        Line2D([0], [0], color='gray', lw=1.5, linestyle='-', alpha=0.6,
               label='模型预测: x_t -> mu_{t-1} (神经网络)'),
        Line2D([0], [0], color='steelblue', lw=1.5, linestyle='--', alpha=0.8,
               label='噪声采样: mu_{t-1} -> x_{t-1} (随机性)'),
    ]
    ax_rev.legend(handles=legend_rev, loc='upper left', fontsize=9, framealpha=0.9)
    ax_rev.set_xlabel("PCA Component 1", fontsize=12)
    ax_rev.set_ylabel("PCA Component 2", fontsize=12)
    ax_rev.set_title("反向马尔科夫过程: 当前状态 -> 模型预测均值 -> 采样 -> 新状态 -> ...",
                      fontsize=14, fontweight='bold')
    ax_rev.grid(True, alpha=0.15)

    # ─── Explanation ─────────────────────────────────────────────
    ax_text.axis('off')
    explanation = (
        "【逐步马尔科夫过程详解】\n\n"
        "每一步包含两个动作:\n\n"
        "  1. 确定性的均值偏移 (灰色实线箭头):\n"
        "     前向: mu = sqrt(ab_b/ab_a) * x_a — 把上一步的采样点缩放，作为新高斯的中心\n"
        "     反向: mu = f(x_t, t) — 神经网络根据当前状态预测去噪后的中心\n\n"
        "  2. 随机性的噪声采样 (彩色虚线箭头):\n"
        "     从以 mu 为中心、sigma 为标准差的高斯分布中采样一个点，作为下一步的状态\n"
        "     虚线圆圈 = 这一段区间的累积高斯分布范围,  + 号 = 圆心 (均值),  圆点 = 实际采到的样本\n\n"
        "注意: 虚线圆圈的大小反映的是两个显示步之间的累积条件方差 (1 - ab_b/ab_a)，而非单步 beta。\n"
        "随着 t 增大，每段的累积方差越来越大 (圆越大)，均值向原点收缩，最终逼近标准高斯 N(0,I)。\n"
        "反向过程中，模型从噪声出发，每一步预测 \"往哪走能接近真实图片\"，逐步聚焦到数据分布。"
    )
    ax_text.text(0.02, 0.95, explanation, transform=ax_text.transAxes,
                 fontsize=10.5, verticalalignment='top', fontfamily='sans-serif',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#fff8f0',
                           edgecolor='darkorange', alpha=0.9))

    plt.savefig(os.path.join(OUT_DIR, "ddpm_markov_steps.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved to {OUT_DIR}/ddpm_markov_steps.png")


# ─── Main ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    model = get_model()
    model.eval()

    print("Computing forward trajectories (noising)...")
    x0 = pick_images(N_TRAJECTORIES)
    fwd_traj, fwd_ts, fwd_imgs = compute_forward_trajectories(model, x0)

    print("Computing reverse trajectories (sampling)...")
    rev_traj, rev_ts, rev_imgs = compute_reverse_trajectories(model, N_TRAJECTORIES)

    print("Plotting V1 (original: single image Gaussian)...")
    plot_trajectories(fwd_traj, rev_traj, fwd_imgs, rev_imgs, model)

    print("Plotting V2 (all images' Gaussians in one figure)...")
    plot_all_gaussians(fwd_traj, rev_traj, fwd_imgs, rev_imgs, model)

    print("Plotting V3 (individual per-image figures)...")
    plot_individual(fwd_traj, rev_traj, fwd_imgs, rev_imgs, model)

    print("Plotting V4 (Markov chain structure)...")
    plot_markov_chain(model)

    print("Plotting V5 (Markov step-by-step mechanics in PCA space)...")
    plot_markov_pca(model)

    print("Done!")
