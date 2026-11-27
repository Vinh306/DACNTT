import numpy as np
import torch


# 1. Counterfactual Validity
def label_flip_validity(probs_source, probs_cf):
    valid = probs_cf.argmax(dim=1) != probs_source.argmax(dim=1)     
    return valid.float().mean().item(), valid

# 2 confidence drop
def confidence_at_source_class(probs_source, probs_cf):
    k = probs_source.argmax(dim=1, keepdim=True)                    
    conf_source = probs_source.gather(1, k).squeeze(1)              
    conf_cf = probs_cf.gather(1, k).squeeze(1)                      
    return conf_source, conf_cf, conf_source - conf_cf

# 3. FID
class InceptionFeatures:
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
        features = self.model(images_01)[0] # (N, 2048, 1, 1)
        return features.squeeze(3).squeeze(2).float().cpu() # (N, 2048)


def frechet_distance(features_a, features_b):
    from pytorch_fid.fid_score import calculate_frechet_distance

    a = features_a.numpy().astype(np.float64)
    b = features_b.numpy().astype(np.float64)
    mu_a, mu_b = a.mean(axis=0), b.mean(axis=0)
    sigma_a, sigma_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    return float(calculate_frechet_distance(mu_a, sigma_a, mu_b, sigma_b))


# 4. Pairwise LPIPS Diversity
class LPIPSMetric:
    def __init__(self, net="alex", device="cpu"):
        try:
            import lpips
        except ImportError as error:
            raise ImportError("Thiếu gói lpips. Cài bằng: pip install lpips") from error

        self.model = lpips.LPIPS(net=net).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def pairwise_diversity(self, x_hat, num_hypotheses):
        M = num_hypotheses
        if M < 2:
            b = x_hat.shape[0] // max(M, 1)
            return x_hat.new_zeros(b)

        b = x_hat.shape[0] // M
        # Reshape thành (b, M, 3, H, W)
        x_grouped = x_hat.view(b, M, *x_hat.shape[1:])

        # Lấy tất cả các cặp chỉ số (i, j) với 1 <= i < j <= K
        idx_i, idx_j = torch.triu_indices(M, M, offset=1, device=x_hat.device)

        # Gom tất cả các cặp của batch để tính song song trong 1 forward pass
        pairs_i = x_grouped[:, idx_i].reshape(-1, *x_hat.shape[1:]) 
        pairs_j = x_grouped[:, idx_j].reshape(-1, *x_hat.shape[1:])

        # Tính LPIPS cho tất cả các cặp
        dists = self.model(pairs_i, pairs_j).view(b, -1) # (b, P)

        # Trung bình theo các cặp của mỗi ảnh, nhân hệ số 2 / (K*(K-1))
        return dists.mean(dim=1) # (b,)


# Tiện ích thống kê
def describe(values):
    values = values.float()
    return {
        "mean": values.mean().item(),
        "std": values.std().item() if values.numel() > 1 else 0.0,
        "median": values.median().item(),
        "min": values.min().item(),
        "max": values.max().item(),
    }