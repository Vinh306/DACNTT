"""
Các chỉ số đánh giá ảnh phản thực.

1. Counterfactual Validity (CV):
       CV(X, X_c) = sum_x 1( ||f(x) - f(x_c)|| > tau ) / |X|        (tau = 0.8)
   f(.) là vector xác suất đầu ra của classifier. Tài liệu không nêu rõ loại chuẩn ||.||,
   nên mặc định dùng L2 (có thể đổi sang L1 bằng tham số norm).

2. Rarity Score (RS):
       RS(x_g) = (1/k) * sum_{x_r in NN_k(x_g)} || phi(x_g) - phi(x_r) ||_2
   NN_k(x_g) là k mẫu THẬT gần x_g nhất trong không gian đặc trưng phi. RS càng lớn thì mẫu
   càng "hiếm" (ít giống dữ liệu thật). Tài liệu không nêu giá trị k nên để tham số.

3. FID: khoảng cách Frechet giữa phân phối đặc trưng Inception-v3 (pool3, 2048 chiều) của
   ảnh phản thực và của ảnh thật. Dùng gói pytorch-fid (pip install pytorch-fid), trọng số
   Inception được tải từ GitHub ở lần chạy đầu tiên.
"""

import numpy as np
import torch


# ----------------------------------------------------------------------------
# 1. Counterfactual Validity
# ----------------------------------------------------------------------------
def prediction_gap(probs_original, probs_counterfactual, norm="l2"):
    """
    ||f(x) - f(x_c)|| cho từng cặp (ảnh gốc, ảnh phản thực).

    probs_original       : (n, C) xác suất của classifier trên ảnh gốc (đã lặp cho từng phản thực)
    probs_counterfactual : (n, C) xác suất của classifier trên ảnh phản thực
    Trả về: (n,)
    """
    difference = probs_counterfactual - probs_original
    if norm == "l2":
        return torch.sqrt((difference * difference).sum(dim=-1))
    if norm == "l1":
        return difference.abs().sum(dim=-1)
    raise ValueError(f"norm phải là 'l2' hoặc 'l1', nhận được '{norm}'")


def counterfactual_validity(probs_original, probs_counterfactual, tau=0.8, norm="l2"):
    """
    Trả về (cv, valid):
        cv    : tỷ lệ phản thực có ||f(x) - f(x_c)|| > tau (số thực)
        valid : (n,) mảng bool, True nếu phản thực đó hợp lệ
    """
    gap = prediction_gap(probs_original, probs_counterfactual, norm=norm)
    valid = gap > tau
    return valid.float().mean().item(), valid


# ----------------------------------------------------------------------------
# 2. Rarity Score
# ----------------------------------------------------------------------------
@torch.no_grad()
def rarity_scores(phi_generated, phi_real, k=5, chunk_size=1024):
    """
    RS(x_g) = trung bình khoảng cách L2 từ phi(x_g) tới k đặc trưng thật gần nhất.

    phi_generated : (n, D) đặc trưng của ảnh phản thực
    phi_real      : (m, D) đặc trưng của ảnh thật làm tham chiếu
    Trả về: (n,) điểm RS của từng ảnh phản thực.
    """
    if k > phi_real.shape[0]:
        raise ValueError(f"k={k} lớn hơn số ảnh tham chiếu ({phi_real.shape[0]})")

    scores = []
    for start in range(0, phi_generated.shape[0], chunk_size):
        chunk = phi_generated[start:start + chunk_size]
        distances = torch.cdist(chunk.float(), phi_real.float())             # (chunk, m)
        nearest = distances.topk(k, dim=1, largest=False).values             # (chunk, k)
        scores.append(nearest.mean(dim=1))
    return torch.cat(scores)


# ----------------------------------------------------------------------------
# 3. FID
# ----------------------------------------------------------------------------
class InceptionFeatures:
    """
    Trích đặc trưng pool3 (2048 chiều) của Inception-v3 dùng cho FID.
    Đầu vào: ảnh trong [0, 1], shape (N, 3, H, W). Gói pytorch-fid tự resize về 299
    và chuẩn hóa về [-1, 1].
    """

    def __init__(self, device):
        try:
            from pytorch_fid.inception import InceptionV3
        except ImportError as error:
            raise ImportError("Thiếu gói pytorch-fid. Cài bằng: pip install pytorch-fid") from error

        block_index = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
        self.model = InceptionV3([block_index]).to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, images_01):
        features = self.model(images_01)[0]                                  # (N, 2048, 1, 1)
        return features.squeeze(3).squeeze(2).float().cpu()                  # (N, 2048)


def frechet_distance(features_a, features_b):
    """FID giữa hai tập đặc trưng (n_a, 2048) và (n_b, 2048)."""
    from pytorch_fid.fid_score import calculate_frechet_distance

    a = features_a.numpy().astype(np.float64)
    b = features_b.numpy().astype(np.float64)
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    sigma_a, sigma_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    return float(calculate_frechet_distance(mu_a, sigma_a, mu_b, sigma_b))


# ----------------------------------------------------------------------------
# Tiện ích thống kê
# ----------------------------------------------------------------------------
def describe(values):
    """mean, std, median, min, max của một tensor 1 chiều."""
    values = values.float()
    return {
        "mean": values.mean().item(),
        "std": values.std().item() if values.numel() > 1 else 0.0,
        "median": values.median().item(),
        "min": values.min().item(),
        "max": values.max().item(),
    }