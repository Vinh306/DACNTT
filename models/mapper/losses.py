import math
import torch
import torch.nn.functional as F


def target_loss(logits_hat, target_class, num_hypotheses, min_confidence=0.0):
    # Lặp lớp đích cho M giả thuyết: (B,) -> (B*M,)
    target_flat = target_class.repeat_interleave(num_hypotheses)
    log_probs = F.log_softmax(logits_hat.float(), dim=-1) # (B*M, C)
    log_p_target = log_probs.gather(1, target_flat.unsqueeze(1)).squeeze(1)  # (B*M,)
    per_sample = -log_p_target # (B*M,)
    if min_confidence > 0.0:
        threshold = -math.log(min_confidence)
        per_sample = F.relu(per_sample - threshold)

    return per_sample.mean(), log_p_target.exp().detach()

def similarity_loss(phi_hat, phi_x, num_hypotheses, d_star):
    phi_x_repeated = phi_x.repeat_interleave(num_hypotheses, dim=0) # (B*M, D)
    diff = phi_hat.float() - phi_x_repeated.float() # (B*M, D)
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12) # (B*M,)
    excess = torch.clamp(dist, min=d_star) - d_star # max(dist, d*) - d*
    return (excess * excess).mean(), dist.detach()

def diversity_loss(phi_hat, batch_size, num_hypotheses, margin=0.0):
    if num_hypotheses < 2:
        zero = phi_hat.new_zeros(())
        return zero, zero
    phi = phi_hat.float().view(batch_size, num_hypotheses, -1) # (B, M, D)
    diff = phi.unsqueeze(2) - phi.unsqueeze(1) # (B, M, M, D)
    sq_dist = (diff * diff).sum(dim=-1) # (B, M, M)
    # Mặt nạ bỏ đường chéo (j == i)
    off_diagonal = ~torch.eye(num_hypotheses, dtype=torch.bool, device=phi.device)
    off_diagonal = off_diagonal.unsqueeze(0).float() # (1, M, M)
    if margin > 0.0:
        per_pair = F.relu(margin - sq_dist) # phạt khi các cặp quá gần
    else:
        per_pair = -sq_dist # đúng công thức: -||.||^2
    per_pair = per_pair * off_diagonal
    loss_per_hypothesis = per_pair.sum(dim=-1) # (B, M): tổng theo j != i
    loss = loss_per_hypothesis.mean()
    mean_sq_dist = (sq_dist * off_diagonal).sum() / (batch_size * num_hypotheses * (num_hypotheses - 1))
    return loss, mean_sq_dist.detach()

def compute_counterfactual_losses(logits_hat, phi_hat, phi_x, target_class, num_hypotheses, d_star, lambda_target=1.0, 
                                lambda_sim=1.0, lambda_div=0.1, div_margin=0.0, target_min_confidence=0.0,):
    batch_size = target_class.shape[0]
    loss_target, p_target = target_loss(
        logits_hat, target_class, num_hypotheses, min_confidence=target_min_confidence
    )
    loss_sim, dist = similarity_loss(phi_hat, phi_x, num_hypotheses, d_star)
    loss_div, mean_sq_pair_dist = diversity_loss(
        phi_hat, batch_size, num_hypotheses, margin=div_margin
    )
    total = lambda_target * loss_target + lambda_sim * loss_sim + lambda_div * loss_div
    # Các số liệu theo dõi
    target_flat = target_class.repeat_interleave(num_hypotheses)
    flip_rate = (logits_hat.argmax(dim=-1) == target_flat).float().mean()
    logs = {
        "loss": total.detach(),
        "loss_target": loss_target.detach(),
        "loss_sim": loss_sim.detach(),
        "loss_div": loss_div.detach(),
        "p_target": p_target.mean(), # xác suất trung bình của lớp đích
        "flip_rate": flip_rate.detach(), # tỷ lệ ảnh phản thực được classifier xếp vào lớp đích
        "phi_dist": dist.mean(), # khoảng cách phi trung bình tới ảnh gốc
        "within_d": (dist <= d_star).float().mean(), # tỷ lệ ảnh nằm trong bán kính d*
        "pair_sq_dist": mean_sq_pair_dist, # bình phương khoảng cách trung bình giữa các giả thuyết
    }
    return total, logs