"""
Ba hàm loss cho mạng mapper F, viết đúng theo công thức:

    L_target(w_i) = - log f_k( G(w_i) )
    L_sim(w_i)    = ( max( || phi(G(w_i)) - phi(x) ||_2 , d* ) - d* ) ^ 2
    L_div(w_i)    = - sum_{j != i} || phi(G(w_i)) - phi(G(w_j)) ||_2 ^ 2

Ký hiệu:
    B   : số ảnh gốc trong batch
    M   : số giả thuyết cho mỗi ảnh gốc
    C   : số lớp của classifier (hộp đen f)
    D   : số chiều của vector đặc trưng phi
    k   : lớp đích (target_class)
    x   : ảnh gốc (ở đây là ảnh tái tạo G(w), xem train.py)
    G(w_i) : ảnh phản thực thứ i, sinh từ w_i = w + scale * delta_i

Quy ước thứ tự: ảnh phản thực được flatten từ (B, M) thành (B*M) theo kiểu
chỉ số = b * M + m. Vì vậy các tensor theo ảnh gốc phải được lặp bằng
repeat_interleave(M) để khớp thứ tự.
"""

import math
import torch
import torch.nn.functional as F


def target_loss(logits_hat, target_class, num_hypotheses, min_confidence=0.0):
    """
    logits_hat   : (B*M, C) logit của classifier trên các ảnh phản thực
    target_class : (B,) lớp đích của từng ảnh gốc
    min_confidence: nếu > 0, loss được cắt khi f_k đã đạt ngưỡng này,
                    loss = max(0, -log f_k + log(min_confidence)).
                    Mặc định 0 = đúng công thức gốc, không cắt.

    Trả về: (loss_scalar, p_target) với p_target là (B*M) xác suất lớp đích.
    """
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
    """
    Nếu khoảng cách <= d* thì loss = 0, vượt d* thì phạt bình phương phần vượt.
    phi_hat : (B*M, D) đặc trưng của ảnh phản thực
    phi_x   : (B, D) đặc trưng của ảnh gốc
    d_star  : float ngưỡng d* 
    Trả về: (loss_scalar, dist) với dist là (B*M) khoảng cách L2.
    """
    phi_x_repeated = phi_x.repeat_interleave(num_hypotheses, dim=0) # (B*M, D)

    diff = phi_hat.float() - phi_x_repeated.float() # (B*M, D)
    # Cộng 1e-12 trong căn để đạo hàm không bị NaN khi khoảng cách đúng bằng 0
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12) # (B*M,)

    excess = torch.clamp(dist, min=d_star) - d_star # max(dist, d*) - d*
    return (excess * excess).mean(), dist.detach()


def diversity_loss(phi_hat, batch_size, num_hypotheses, margin=0.0):
    """
    Chỉ so sánh các giả thuyết của CÙNG một ảnh gốc.
    margin: nếu > 0, thay -sq_dist bằng max(0, margin - sq_dist) để loss bị chặn.
    Trả về: (loss_scalar, mean_sq_dist) với mean_sq_dist là bình phương khoảng
    cách trung bình giữa các cặp giả thuyết.
    """
    if num_hypotheses < 2:
        zero = phi_hat.new_zeros(())
        return zero, zero

    phi = phi_hat.float().view(batch_size, num_hypotheses, -1) # (B, M, D)

    # Tính bình phương khoảng cách từng cặp mà KHÔNG dùng torch.cdist, vì cdist có đạo hàm NaN tại khoảng cách 0.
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
    """
    Loss tổng = lambda_target * L_target + lambda_sim * L_sim + lambda_div * L_div
    Trả về:
        total : tensor vô hướng có gradient
        logs  : dict các số liệu (đã detach) để ghi log
    """
    batch_size = target_class.shape[0]

    loss_target, p_target = target_loss(
        logits_hat, target_class, num_hypotheses, min_confidence=target_min_confidence
    )
    loss_sim, dist = similarity_loss(phi_hat, phi_x, num_hypotheses, d_star)
    loss_div, mean_sq_pair_dist = diversity_loss(
        phi_hat, batch_size, num_hypotheses, margin=div_margin
    )

    total = lambda_target * loss_target + lambda_sim * loss_sim + lambda_div * loss_div

    # Các số liệu theo dõi (không tham gia huấn luyện)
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