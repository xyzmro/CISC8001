"""Frozen visual encoder and density scorers for the observation-based signals.

The encoder is deliberately small and frozen: the failure signals must be
computable from what a deployed policy already sees, without any extra
training.  On this machine MobileNetV3-Large (ImageNet) weights are already in
``~/.cache/torch`` so the demo runs fully offline; ResNet-50/101 and VGG-16 are
available too, and ``random`` gives an untrained reference encoder.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

from fdlib.config import VisualConfig

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class VisualEncoder:
    """Encode ``(N, n_cam, H, W, 3)`` uint8 images to L2-normalised features."""

    def __init__(self, cfg: Optional[VisualConfig] = None):
        self.cfg = cfg or VisualConfig()
        self.device = torch.device(
            self.cfg.device if torch.cuda.is_available() else "cpu"
        )
        self.net, self.feat_dim = self._build(self.cfg.extractor)
        self.net.eval().to(self.device)
        for p in self.net.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ build
    def _build(self, name: str):
        name = name.lower()
        if name == "mobilenet_v3_large":
            try:
                m = models.mobilenet_v3_large(weights="IMAGENET1K_V1")
            except Exception as exc:
                raise RuntimeError("Cannot load pretrained MobileNet weights; cache them before the experiment") from exc
            net = torch.nn.Sequential(m.features, torch.nn.AdaptiveAvgPool2d(1))
            return net, 960
        if name in ("resnet50", "resnet101"):
            ctor = models.resnet50 if name == "resnet50" else models.resnet101
            try:
                m = ctor(weights="IMAGENET1K_V1")
            except Exception as exc:
                raise RuntimeError(f"Cannot load pretrained {name} weights; cache them before the experiment") from exc
            net = torch.nn.Sequential(*list(m.children())[:-1])
            return net, 2048
        if name == "vgg16":
            try:
                m = models.vgg16(weights="IMAGENET1K_V1")
            except Exception as exc:
                raise RuntimeError("Cannot load pretrained VGG weights; cache them before the experiment") from exc
            net = torch.nn.Sequential(m.features, torch.nn.AdaptiveAvgPool2d(1))
            return net, 512
        if name == "random":
            torch.manual_seed(0)
            m = models.mobilenet_v3_large(weights=None)
            return torch.nn.Sequential(m.features, torch.nn.AdaptiveAvgPool2d(1)), 960
        raise ValueError(f"unknown visual extractor: {name}")

    # ----------------------------------------------------------------- encode
    @torch.no_grad()
    def encode(self, images: np.ndarray) -> np.ndarray:
        """``images``: (N, n_cam, H, W, 3) uint8 -> (N, n_cam * feat_dim) float32."""
        if images.ndim == 4:
            images = images[:, None]
        n, n_cam, h, w, _ = images.shape
        x = torch.from_numpy(images.reshape(n * n_cam, h, w, 3)).to(self.device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=128, mode="bilinear", align_corners=False)
        x = (x - IMAGENET_MEAN.to(self.device)) / IMAGENET_STD.to(self.device)
        feats = self.net(x).reshape(n * n_cam, -1)
        feats = F.normalize(feats, dim=1).reshape(n, n_cam * self.feat_dim)
        return feats.cpu().numpy().astype(np.float32)


class DensityScorer:
    """Novelty score over a bank of nominal features.

    ``knn``          mean distance to the ``k`` nearest nominal features (higher = novel)
    ``gaussian``     mean squared z-score w.r.t. the nominal marginals (higher = novel)
    ``mahalanobis``  squared Mahalanobis distance with shrunk full covariance
    """

    def __init__(self, mode: str = "knn", k: int = 10, device: str = "cuda:0"):
        self.mode = mode
        self.k = int(k)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.bank: Optional[torch.Tensor] = None
        self.times: Optional[np.ndarray] = None
        self.mean: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None
        self.precision: Optional[torch.Tensor] = None

    def fit(self, feats: np.ndarray, times: Optional[np.ndarray] = None) -> None:
        feats = np.asarray(feats, dtype=np.float32)
        self.bank = torch.from_numpy(feats).to(self.device)
        self.times = None if times is None else np.asarray(times, dtype=np.float32)
        if self.mode in ("gaussian", "mahalanobis"):
            self.mean = self.bank.mean(dim=0)
            self.std = self.bank.std(dim=0) + 1e-4
        if self.mode == "mahalanobis":
            # shrunk covariance: with n <= d the empirical covariance is singular
            x = (self.bank - self.mean).double()
            n = max(x.shape[0] - 1, 1)
            cov = (x.t() @ x) / n
            diag = torch.diag(torch.diagonal(cov).clamp_min(1e-6))
            lam = 0.1
            cov = (1.0 - lam) * cov + lam * diag
            self.precision = torch.linalg.inv(cov).float()

    def score(self, feat: np.ndarray, t: Optional[float] = None) -> float:
        """Novelty of one feature vector (higher = further from nominal)."""
        if self.bank is None:
            raise RuntimeError("DensityScorer.fit must be called first")
        q = torch.from_numpy(np.asarray(feat, dtype=np.float32)).to(self.device)
        if self.mode == "mahalanobis" and self.precision is not None:
            d = q - self.mean
            return float((d @ self.precision @ d).item())
        if self.mode == "gaussian":
            z = (q - self.mean) / self.std
            return float((z * z).mean().item())
        bank = self.bank
        if self.times is not None and t is not None:
            # time-conditioned: restrict the bank to a temporal neighbourhood
            window = getattr(self, "time_window", 0.1)
            mask = np.abs(self.times - float(t)) <= float(window)
            if mask.sum() >= max(self.k, 5):
                bank = self.bank[torch.from_numpy(mask).to(self.device)]
        dist = torch.cdist(q[None, :], bank)[0]
        k = min(self.k, bank.shape[0])
        return float(torch.topk(dist, k, largest=False).values.mean().item())

    @torch.no_grad()
    def score_many(self, feats: np.ndarray, times=None, batch_size: int = 128) -> np.ndarray:
        """Same density as score(), batching queries with the same phase window."""
        if self.bank is None:
            raise RuntimeError("DensityScorer.fit must be called first")
        feats = np.asarray(feats, dtype=np.float32)
        result = np.empty(len(feats), dtype=np.float32)
        groups = [(np.arange(len(feats)), None)]
        if self.mode == "knn" and self.times is not None and times is not None:
            times = np.asarray(times)
            groups = [(np.flatnonzero(times == t), float(t)) for t in np.unique(times)]
        for ids, phase in groups:
            bank = self.bank
            if phase is not None:
                mask = np.abs(self.times - phase) <= float(getattr(self, "time_window", 0.1))
                if mask.sum() >= max(self.k, 5):
                    bank = bank[torch.from_numpy(mask).to(self.device)]
            for start in range(0, len(ids), batch_size):
                ix = ids[start:start + batch_size]
                query = torch.from_numpy(feats[ix]).to(self.device)
                if self.mode == "gaussian":
                    values = (((query - self.mean) / self.std) ** 2).mean(dim=1)
                elif self.mode == "mahalanobis":
                    delta = query - self.mean
                    values = ((delta @ self.precision) * delta).sum(dim=1)
                else:
                    distances = torch.cdist(query, bank)
                    values = distances.topk(min(self.k, len(bank)), largest=False, dim=1).values.mean(dim=1)
                result[ix] = values.cpu().numpy()
        return result
