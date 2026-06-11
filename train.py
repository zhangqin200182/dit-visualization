"""
Train VAE, DDPM, and Flow Matching on MNIST with a shared DiT backbone.
Saves sample grids per epoch and a final convergence comparison.
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import matplotlib.pyplot as plt
from tqdm import tqdm

from models import VAE, DDPM, FlowMatching

# ─── Config ──────────────────────────────────────────────────────────

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 20
BATCH_SIZE = 256
LR = 3e-4
N_SAMPLES = 64
SAMPLE_EVERY = 20  # save samples every N epochs
OUT_DIR = "outputs"

print(f"Device: {DEVICE}")
os.makedirs(OUT_DIR, exist_ok=True)


# ─── Data ────────────────────────────────────────────────────────────

transform = transforms.Compose([
    transforms.Pad(2),  # 28→32, divisible by patch_size=4
    transforms.ToTensor(),
])

train_data = datasets.MNIST("./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, drop_last=True)


# ─── Training Loop ───────────────────────────────────────────────────

def save_samples(model, name, epoch, device):
    model.eval()
    imgs = model.sample(N_SAMPLES, device)
    grid = make_grid(imgs, nrow=8, normalize=True, value_range=(0, 1))
    path = os.path.join(OUT_DIR, f"{name}_epoch{epoch:02d}.png")
    plt.figure(figsize=(6, 6))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy(), cmap='gray')
    plt.axis('off')
    plt.title(f"{name} — Epoch {epoch}")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close()
    model.train()


def train_one(name, model, epochs=EPOCHS):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    losses = []

    print(f"\n{'='*50}")
    print(f"Training {name}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*50}")

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"[{name}] Epoch {epoch}/{epochs}")
        for batch_idx, (x, _) in enumerate(pbar):
            x = x.to(DEVICE)
            loss = model.loss(x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        print(f"[{name}] Epoch {epoch} — avg loss: {avg_loss:.4f}")

        if epoch % SAMPLE_EVERY == 0 or epoch == 1:
            save_samples(model, name, epoch, DEVICE)

    return losses


if __name__ == '__main__':
    all_losses = {}

    ddpm = DDPM(img_size=32, patch_size=4, embed_dim=128, depth=3, T=1000)
    all_losses["DDPM"] = train_one("DDPM", ddpm, epochs=400)

    fm = FlowMatching(img_size=32, patch_size=4, embed_dim=128, depth=3)
    all_losses["FlowMatching"] = train_one("FlowMatching", fm, epochs=200)

    # ─── Loss Comparison Plot ────────────────────────────────────────

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (name, losses) in zip(axes, all_losses.items()):
        ax.plot(range(1, len(losses) + 1), losses, marker='o', markersize=3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
    plt.suptitle("Training Loss (with [-1,1] normalization fix)", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "loss_comparison_v2.png"), dpi=150)
    plt.close()
    print(f"\nLoss comparison saved to {OUT_DIR}/loss_comparison_v2.png")

    # ─── Side-by-side Final Samples (reuse VAE from round 1) ─────────

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (name, model) in zip(axes, [("DDPM", ddpm), ("FlowMatching", fm)]):
        model.eval()
        model = model.to(DEVICE)
        imgs = model.sample(64, DEVICE)
        grid = make_grid(imgs, nrow=8, normalize=True, value_range=(0, 1))
        ax.imshow(grid.permute(1, 2, 0).cpu().numpy(), cmap='gray')
        ax.set_title(name, fontsize=16)
        ax.axis('off')
    plt.suptitle("Final Generated Samples (fixed normalization)", fontsize=18)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "final_comparison_v2.png"), dpi=150)
    plt.close()
    print(f"Final comparison saved to {OUT_DIR}/final_comparison_v2.png")
    print("\nDone! Check the outputs/ directory for all results.")
