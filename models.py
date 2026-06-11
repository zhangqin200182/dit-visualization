"""
Lightweight DiT backbone + three generative paradigms: VAE, Diffusion (DDPM), Flow Matching.
All share the same Transformer architecture for fair comparison.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── DiT Building Blocks ────────────────────────────────────────────

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        emb = math.log(10000) / (half - 1)
        emb = torch.exp(torch.arange(half, device=t.device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class PatchEmbed(nn.Module):
    def __init__(self, img_size=28, patch_size=4, in_channels=1, embed_dim=128):
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size  # 7 for MNIST
        self.num_patches = self.grid_size ** 2   # 49
        self.proj = nn.Conv2d(in_channels, embed_dim, patch_size, patch_size)

    def forward(self, x):
        # x: (B, C, H, W) -> (B, num_patches, embed_dim)
        return self.proj(x).flatten(2).transpose(1, 2)


class DiTBlock(nn.Module):
    """Transformer block with adaptive layer norm (adaLN-Zero) for time conditioning."""
    def __init__(self, dim, heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        # adaLN modulation: produces (gamma1, beta1, alpha1, gamma2, beta2, alpha2)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        )

    def forward(self, x, c):
        mod = self.adaLN_modulation(c).unsqueeze(1)
        gamma1, beta1, alpha1, gamma2, beta2, alpha2 = mod.chunk(6, dim=-1)

        h = self.norm1(x) * (1 + gamma1) + beta1
        h = x + alpha1 * self.attn(h, h, h, need_weights=False)[0]

        m = self.norm2(h) * (1 + gamma2) + beta2
        h = h + alpha2 * self.mlp(m)
        return h


class DiTBackbone(nn.Module):
    """Lightweight DiT: patchify → transformer blocks → unpatchify."""
    def __init__(self, img_size=28, patch_size=4, in_channels=1, embed_dim=128,
                 depth=3, heads=4, out_channels=None):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, embed_dim))
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.blocks = nn.ModuleList([DiTBlock(embed_dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

        out_ch = out_channels or in_channels
        self.head = nn.Linear(embed_dim, patch_size * patch_size * out_ch)
        self.out_channels = out_ch
        self.patch_size = patch_size
        self.grid_size = self.patch_embed.grid_size

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x, t):
        # x: (B, C, H, W), t: (B,) float in [0, 1] or integer timesteps
        h = self.patch_embed(x) + self.pos_embed
        c = self.time_embed(t)
        for blk in self.blocks:
            h = blk(h, c)
        h = self.norm(h)
        h = self.head(h)
        # unpatchify
        p = self.patch_size
        h = h.reshape(h.shape[0], self.grid_size, self.grid_size, p, p, self.out_channels)
        h = h.permute(0, 5, 1, 3, 2, 4).contiguous()
        h = h.reshape(h.shape[0], self.out_channels, self.grid_size * p, self.grid_size * p)
        return h


# ─── Paradigm 1: VAE ────────────────────────────────────────────────

class VAE(nn.Module):
    def __init__(self, img_size=28, patch_size=4, latent_dim=16, embed_dim=128, depth=3):
        super().__init__()
        self.latent_dim = latent_dim
        # Encoder: image → mu, logvar
        self.encoder = DiTBackbone(img_size, patch_size, 1, embed_dim, depth, out_channels=1)
        grid = img_size // patch_size
        flat_dim = grid * grid * patch_size * patch_size
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)
        # Decoder: z → image
        self.fc_decode = nn.Linear(latent_dim, flat_dim)
        self.decoder = DiTBackbone(img_size, patch_size, 1, embed_dim, depth, out_channels=1)
        self.img_size = img_size

    def encode(self, x):
        h = self.encoder(x, torch.zeros(x.shape[0], device=x.device))
        h = h.flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z):
        h = self.fc_decode(z)
        h = h.reshape(h.shape[0], 1, self.img_size, self.img_size)
        return self.decoder(h, torch.zeros(h.shape[0], device=h.device))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def loss(self, x):
        recon, mu, logvar = self(x)
        recon_loss = F.mse_loss(recon, x, reduction='sum') / x.shape[0]
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape[0]
        return recon_loss + kl_loss

    @torch.no_grad()
    def sample(self, n, device):
        z = torch.randn(n, self.latent_dim, device=device)
        return torch.sigmoid(self.decode(z))


# ─── Paradigm 2: Diffusion (DDPM) ───────────────────────────────────

class DDPM(nn.Module):
    def __init__(self, img_size=28, patch_size=4, embed_dim=128, depth=3, T=1000):
        super().__init__()
        self.img_size = img_size
        self.net = DiTBackbone(img_size, patch_size, 1, embed_dim, depth, out_channels=1)
        self.T = T
        betas = torch.linspace(1e-4, 0.02, T)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_bar', alpha_bar)

    def forward(self, x, t, noise):
        return self.net(x, t.float() / self.T)

    def loss(self, x):
        B = x.shape[0]
        x = x * 2 - 1  # [0,1] → [-1,1]
        t = torch.randint(0, self.T, (B,), device=x.device)
        noise = torch.randn_like(x)
        ab = self.alpha_bar[t][:, None, None, None]
        x_t = ab.sqrt() * x + (1 - ab).sqrt() * noise
        pred_noise = self(x_t, t, noise)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, n, device):
        x = torch.randn(n, 1, self.img_size, self.img_size, device=device)
        for t in reversed(range(self.T)):
            t_batch = torch.full((n,), t, device=device, dtype=torch.long)
            pred = self(x, t_batch, None)
            ab = self.alpha_bar[t]
            alpha = self.alphas[t]
            beta = self.betas[t]
            x = (1 / alpha.sqrt()) * (x - (beta / (1 - ab).sqrt()) * pred)
            if t > 0:
                x = x + beta.sqrt() * torch.randn_like(x)
        return (x * 0.5 + 0.5).clamp(0, 1)  # [-1,1] → [0,1]


# ─── Paradigm 3: Flow Matching ──────────────────────────────────────

class FlowMatching(nn.Module):
    def __init__(self, img_size=28, patch_size=4, embed_dim=128, depth=3):
        super().__init__()
        self.img_size = img_size
        self.net = DiTBackbone(img_size, patch_size, 1, embed_dim, depth, out_channels=1)

    def loss(self, x):
        B = x.shape[0]
        x = x * 2 - 1  # [0,1] → [-1,1]
        t = torch.rand(B, device=x.device)
        noise = torch.randn_like(x)
        # Linear interpolation: x_t = (1-t)*noise + t*x
        t_expand = t[:, None, None, None]
        x_t = (1 - t_expand) * noise + t_expand * x
        # Target velocity: dx/dt = x - noise
        target_v = x - noise
        pred_v = self.net(x_t, t)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(self, n, device, steps=50):
        x = torch.randn(n, 1, self.img_size, self.img_size, device=device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((n,), i * dt, device=device)
            v = self.net(x, t)
            x = x + v * dt
        return (x * 0.5 + 0.5).clamp(0, 1)  # [-1,1] → [0,1]
