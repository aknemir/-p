"""Küçük U-Net: (harita, başlangıç, hedef) -> yol ısı haritası."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Encoder 64 -> 32 -> 16 -> 8 (darboğaz), decoder geri 64'e çıkar.

    Atlama bağlantıları (skip connections) encoder'daki ince ayrıntıları
    (engel kenarları) decoder'a taşır. Çıktı logit'tir; olasılık için sigmoid.
    """

    def __init__(self, in_ch: int = 3, base: int = 32):
        super().__init__()
        b = base
        self.enc1 = conv_block(in_ch, b)        # 64x64
        self.enc2 = conv_block(b, 2 * b)        # 32x32
        self.enc3 = conv_block(2 * b, 4 * b)    # 16x16
        self.bott = conv_block(4 * b, 8 * b)    # 8x8
        self.up3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, stride=2)
        self.dec3 = conv_block(8 * b, 4 * b)
        self.up2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2)
        self.dec2 = conv_block(4 * b, 2 * b)
        self.up1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2)
        self.dec1 = conv_block(2 * b, b)
        self.head = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        z = self.bott(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up3(z), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


def dice_loss(logits, target, eps: float = 1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    union = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + eps) / (union + eps)).mean()


def bce_dice_loss(logits, target, pos_weight: float = 10.0):
    """Ağırlıklı BCE + Dice.

    Yol pikselleri haritanın ~%1'i. Düz BCE ile model "her yer 0" deyip
    %99 doğruluk alır. pos_weight yol piksellerindeki hatayı büyütür, Dice ise
    doğrudan "tahmin ile yol ne kadar örtüşüyor" sorusunu optimize eder.
    """
    pw = torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
    return bce + dice_loss(logits, target)


def to_tensor(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(X.astype(np.float32))


def dilate(Y: torch.Tensor, k: int) -> torch.Tensor:
    """Yol maskesini k piksel kalınlaştırır (k=0: değişmez).

    Aynı uzunlukta birçok en kısa yol olabilir; A* bunlardan sadece birini
    verir. Maskeyi biraz kalınlaştırmak modele "yolun geçtiği koridoru"
    öğretir ve etiketteki bu keyfiliği azaltır.
    """
    if k <= 0:
        return Y
    return F.max_pool2d(Y, 2 * k + 1, stride=1, padding=k)


class HeatmapPredictor:
    """Eğitilmiş modeli yükleyip tek bir harita için ısı haritası üretir."""

    def __init__(self, path: str = "models/unet_best.pt", device: str = "cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        self.model = UNet(base=ckpt.get("base", 32)).to(device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.device = device

    @torch.no_grad()
    def __call__(self, grid, start, goal) -> np.ndarray:
        from .dataset import make_input
        x = to_tensor(make_input(grid, start, goal)[None]).to(self.device)
        return torch.sigmoid(self.model(x))[0, 0].cpu().numpy()

    @torch.no_grad()
    def batch(self, X: np.ndarray, bs: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(self.model(to_tensor(X[i:i + bs]).to(self.device)))[:, 0].cpu().numpy())
        return np.concatenate(out)
