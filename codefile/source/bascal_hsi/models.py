from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SSCBSSelector(nn.Module):
    '''Spectral-Spatial Contrastive Band Selection (SS-CBS).'''

    def __init__(self, num_bands: int, selected_bands: int = 32, temperature: float = 0.15):
        super().__init__()
        self.num_bands = num_bands
        self.selected_bands = min(selected_bands, num_bands)
        self.temperature = temperature
        self.band_logits = nn.Parameter(torch.zeros(num_bands))
        self.proj = nn.Sequential(
            nn.Linear(num_bands, 64),
            nn.GELU(),
            nn.Linear(64, 32),
        )

    def forward(self, cube: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # cube: (H, W, B)
        h, w, b = cube.shape
        weights = F.softmax(self.band_logits / self.temperature, dim=0)
        selected_idx = torch.topk(self.band_logits, k=self.selected_bands, largest=True).indices
        selected_idx, _ = torch.sort(selected_idx)

        # Soft-gated cube for differentiable contrastive training
        gated = cube * weights.view(1, 1, b)
        flat = gated.reshape(-1, b)
        z = F.normalize(self.proj(flat), dim=-1)

        # Spatial neighbor pairs for contrastive alignment
        grid_z = z.view(h, w, -1)
        z_right = grid_z[:, 1:, :].reshape(-1, z.shape[-1])
        z_curr = grid_z[:, :-1, :].reshape(-1, z.shape[-1])
        pos_sim = (z_curr * z_right).sum(dim=-1) / self.temperature
        neg_logits = torch.matmul(z_curr[: min(512, len(z_curr))], z.T) / self.temperature
        contrastive_loss = -pos_sim[: min(512, len(z_curr))].mean() + torch.logsumexp(neg_logits, dim=-1).mean() * 0.05

        selected_cube = cube[:, :, selected_idx]
        return selected_cube, selected_idx, contrastive_loss


class DSCCWithBARL(nn.Module):
    '''Dual-stage Spectrum-Constrained Clustering with Boundary-Adaptive Refinement Layer (BARL).'''

    def __init__(self, num_supertokens: int = 64, spatial_weight: float = 0.25, grad_thresh: float = 0.35):
        super().__init__()
        self.num_supertokens = num_supertokens
        self.spatial_weight = spatial_weight
        self.grad_thresh = grad_thresh

    def forward(self, cube: torch.Tensor) -> Dict[str, torch.Tensor]:
        # cube: (H, W, C)
        h, w, c = cube.shape
        device = cube.device

        # Stage 1: Initial spatial grid seeds
        gh = max(2, int(np.sqrt(self.num_supertokens * h / max(w, 1))))
        gw = max(2, int(np.ceil(self.num_supertokens / gh)))
        rows = torch.linspace(0, h - 1, gh, device=device)
        cols = torch.linspace(0, w - 1, gw, device=device)
        yy, xx = torch.meshgrid(rows, cols, indexing="ij")
        seed_y = yy.reshape(-1)
        seed_x = xx.reshape(-1)
        k = seed_y.numel()

        py, px = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        coords = torch.stack([py.reshape(-1) / max(h, 1), px.reshape(-1) / max(w, 1)], dim=-1)
        seed_coords = torch.stack([seed_y / max(h, 1), seed_x / max(w, 1)], dim=-1)

        spec = cube.reshape(-1, c)
        seed_spec = cube[seed_y.long(), seed_x.long(), :]

        # Stage 2: Spectrum-constrained soft assignment
        spec_dist = torch.cdist(spec, seed_spec)
        coord_dist = torch.cdist(coords, seed_coords)
        assign = F.softmax(-(spec_dist + self.spatial_weight * coord_dist), dim=-1)

        # BARL: Compute spectral gradient & spatial discontinuity map
        dx = torch.zeros((h, w), device=device)
        dy = torch.zeros((h, w), device=device)
        dx[:, 1:] = (cube[:, 1:, :] - cube[:, :-1, :]).norm(dim=-1)
        dy[1:, :] = (cube[1:, :, :] - cube[:-1, :, :]).norm(dim=-1)
        boundary_risk = torch.sqrt(dx ** 2 + dy ** 2)
        boundary_risk = boundary_risk / (boundary_risk.max() + 1e-6)

        # Sharpen assignment on high-risk boundary pixels to avoid cross-boundary bleeding
        risk_flat = boundary_risk.reshape(-1, 1)
        refined_assign = F.softmax(
            torch.log(assign + 1e-6) * (1.0 + 1.5 * risk_flat),
            dim=-1,
        )

        # Pool supertoken features: (K, C)
        denom = refined_assign.sum(dim=0, keepdim=True).T + 1e-6
        supertoken_feats = torch.matmul(refined_assign.T, spec) / denom
        hard_labels = refined_assign.argmax(dim=-1).view(h, w)

        # Build adjacency matrix from spatial proximity & spectral similarity
        sim = F.cosine_similarity(supertoken_feats.unsqueeze(1), supertoken_feats.unsqueeze(0), dim=-1)
        adj = torch.sigmoid(4.0 * (sim - 0.5))
        adj = adj / (adj.sum(dim=-1, keepdim=True) + 1e-6)

        return {
            "supertoken_feats": supertoken_feats,
            "assign": refined_assign,
            "hard_labels": hard_labels,
            "boundary_risk": boundary_risk,
            "adj": adj,
        }


class BidirectionalSSM(nn.Module):
    '''Bidirectional Selective State-Space Network (Bi-SSM) across spectral bands.'''

    def __init__(self, in_channels: int, embed_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, embed_dim)
        self.fwd_gru = nn.GRU(embed_dim, embed_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.bwd_gru = nn.GRU(embed_dim, embed_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, B)
        seq = self.in_proj(x).unsqueeze(1).repeat(1, min(x.shape[-1], 16), 1)
        # Modulate sequence with band-wise selective delta
        band_scale = torch.linspace(0.5, 1.5, seq.shape[1], device=x.device).view(1, -1, 1)
        seq = seq * band_scale
        fwd_out, _ = self.fwd_gru(seq)
        bwd_out, _ = self.bwd_gru(torch.flip(seq, dims=[1]))
        bwd_out = torch.flip(bwd_out, dims=[1])
        combined = torch.cat([fwd_out.mean(dim=1), bwd_out.mean(dim=1)], dim=-1)
        return self.norm(self.gate(combined) + self.in_proj(x))


class FrequencyAwareKAN(nn.Module):
    '''Frequency-Aware Kolmogorov-Arnold Network (FA-KAN).'''

    def __init__(self, in_channels: int, embed_dim: int = 64, num_knots: int = 5):
        super().__init__()
        self.num_knots = num_knots
        self.centers = nn.Parameter(torch.linspace(-1.5, 1.5, num_knots))
        self.spline_weights = nn.Parameter(torch.randn(in_channels, num_knots, embed_dim) * 0.08)
        self.freq_proj = nn.Linear(in_channels, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C)
        x_norm = torch.tanh(x)
        basis = torch.exp(-((x_norm.unsqueeze(-1) - self.centers.view(1, 1, -1)) ** 2) / 0.45)
        spline_out = torch.einsum("nck,ckd->nd", basis, self.spline_weights)

        # FFT frequency decomposition along channel dimension
        fft_mag = torch.abs(torch.fft.rfft(x, dim=-1))
        fft_padded = F.pad(fft_mag, (0, max(0, x.shape[-1] - fft_mag.shape[-1])))[:, : x.shape[-1]]
        freq_out = self.freq_proj(fft_padded)
        return self.norm(spline_out + 0.5 * freq_out)


class MultiScaleGAT(nn.Module):
    '''Multi-Scale Graph Attention Network (MS-GAT) over supertokens.'''

    def __init__(self, in_dim: int, embed_dim: int = 64, heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.heads = heads
        self.head_dim = embed_dim // heads
        self.q_proj = nn.Linear(in_dim, embed_dim)
        self.k_proj = nn.Linear(in_dim, embed_dim)
        self.v_proj = nn.Linear(in_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, node_feats: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # node_feats: (K, C), adj: (K, K)
        k, _ = node_feats.shape
        q = self.q_proj(node_feats).view(k, self.heads, self.head_dim).transpose(0, 1)
        kv = self.k_proj(node_feats).view(k, self.heads, self.head_dim).transpose(0, 1)
        v = self.v_proj(node_feats).view(k, self.heads, self.head_dim).transpose(0, 1)

        scores = torch.matmul(q, kv.transpose(-1, -2)) / np.sqrt(self.head_dim)
        mask = (adj + 1e-6).log().unsqueeze(0)
        attn = F.softmax(scores + mask, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v).transpose(0, 1).contiguous().view(k, -1)
        return self.norm(out)


class BoundaryUncertaintyFusionLayer(nn.Module):
    '''BUFL: Adaptively fuses Bi-SSM, FA-KAN, and MS-GAT features.'''

    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * 3 + 1, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 3),
        )
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        ssm_feat: torch.Tensor,
        kan_feat: torch.Tensor,
        gat_feat: torch.Tensor,
        boundary_risk: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # boundary_risk: (N, 1)
        disagreement = (
            (ssm_feat - kan_feat).norm(dim=-1, keepdim=True)
            + (kan_feat - gat_feat).norm(dim=-1, keepdim=True)
        ) * 0.5
        gate_in = torch.cat([ssm_feat, kan_feat, gat_feat, boundary_risk + disagreement], dim=-1)
        weights = F.softmax(self.gate_net(gate_in), dim=-1)
        fused = (
            weights[:, 0:1] * ssm_feat
            + weights[:, 1:2] * kan_feat
            + weights[:, 2:3] * gat_feat
        )
        return self.out_proj(fused), weights


class BoundaryUncertaintyFeedback(nn.Module):
    '''BUF: Estimates boundary risk and refines pixel logits using spatial uncertainty.'''

    def __init__(self, embed_dim: int = 64, num_classes: int = 9):
        super().__init__()
        self.risk_head = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        self.refine_head = nn.Linear(num_classes + 1, num_classes)

    def forward(self, fused_feat: torch.Tensor, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pred_risk = self.risk_head(fused_feat)
        refined_logits = logits + 0.15 * self.refine_head(torch.cat([logits, pred_risk], dim=-1))
        return refined_logits, pred_risk


class BASCALHSIModel(nn.Module):
    '''Complete BASCAL-HSI architecture.'''

    def __init__(
        self,
        num_bands: int,
        num_classes: int,
        selected_bands: int = 32,
        num_supertokens: int = 64,
        embed_dim: int = 64,
        ssm_layers: int = 2,
        kan_grid: int = 5,
        gat_heads: int = 4,
        dropout: float = 0.2,
        spatial_weight: float = 0.25,
    ):
        super().__init__()
        self.selector = SSCBSSelector(num_bands=num_bands, selected_bands=selected_bands)
        self.dscc = DSCCWithBARL(num_supertokens=num_supertokens, spatial_weight=spatial_weight)
        self.bi_ssm = BidirectionalSSM(in_channels=min(selected_bands, num_bands), embed_dim=embed_dim, num_layers=ssm_layers, dropout=dropout)
        self.fa_kan = FrequencyAwareKAN(in_channels=min(selected_bands, num_bands), embed_dim=embed_dim, num_knots=kan_grid)
        self.ms_gat = MultiScaleGAT(in_dim=min(selected_bands, num_bands), embed_dim=embed_dim, heads=gat_heads, dropout=dropout)
        self.bufl = BoundaryUncertaintyFusionLayer(embed_dim=embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.buf = BoundaryUncertaintyFeedback(embed_dim=embed_dim, num_classes=num_classes)

    def forward(self, cube: torch.Tensor) -> Dict[str, torch.Tensor]:
        h, w, _ = cube.shape
        selected_cube, selected_idx, c_loss = self.selector(cube)
        dscc_out = self.dscc(selected_cube)

        flat_spec = selected_cube.reshape(-1, selected_cube.shape[-1])
        ssm_feat = self.bi_ssm(flat_spec)
        kan_feat = self.fa_kan(flat_spec)

        node_gat = self.ms_gat(dscc_out["supertoken_feats"], dscc_out["adj"])
        gat_feat = torch.matmul(dscc_out["assign"], node_gat)

        risk_flat = dscc_out["boundary_risk"].reshape(-1, 1)
        fused_feat, fusion_weights = self.bufl(ssm_feat, kan_feat, gat_feat, risk_flat)

        raw_logits = self.classifier(fused_feat)
        logits, pred_risk = self.buf(fused_feat, raw_logits)

        return {
            "logits": logits.view(h, w, -1),
            "logits_flat": logits,
            "selected_idx": selected_idx,
            "contrastive_loss": c_loss,
            "boundary_risk": dscc_out["boundary_risk"],
            "pred_risk": pred_risk.view(h, w),
            "fusion_weights": fusion_weights,
            "supertoken_labels": dscc_out["hard_labels"],
        }
