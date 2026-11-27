import torch
import torch.nn as nn
 
# PixelNorm: chuẩn hóa từng vector 512 chiều 
class PixelNorm(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps
 
    def forward(self, x):
        # Chia mỗi vector cho căn bậc hai của trung bình bình phương các phần tử của nó.
        mean_square = torch.mean(x * x, dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_square + self.eps)

    

# FCBlock: một lớp fully-connected + LeakyReLU
class FCBlock(nn.Module):
    def __init__(self, in_dim, out_dim, negative_slope=0.2):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.activation = nn.LeakyReLU(negative_slope)
 
    def forward(self, x):
        x = self.linear(x)
        x = self.activation(x)
        return x



# GroupMapper: MLP dùng cho coarse, medium hoặc fine
class GroupMapper(nn.Module):
    def __init__(self, w_dim=512, cond_dim=128, hidden_dim=512, num_hidden_layers=3, zero_init_last_layer=True,):
        super().__init__()
 
        self.pixel_norm = PixelNorm()
 
        input_dim = w_dim + cond_dim
 
        # Khối ẩn đầu tiên: (w_dim + cond_dim) -> hidden_dim
        hidden_blocks = [FCBlock(input_dim, hidden_dim)]
        # Các khối ẩn còn lại: hidden_dim -> hidden_dim
        for _ in range(num_hidden_layers - 1):
            hidden_blocks.append(FCBlock(hidden_dim, hidden_dim))
        self.hidden = nn.Sequential(*hidden_blocks)
 
        # Lớp ra: hidden_dim -> w_dim
        self.output_layer = nn.Linear(hidden_dim, w_dim)
 
        if zero_init_last_layer:
            # Khởi tạo bằng 0 để lúc đầu delta = 0, tức w_hat = w (chưa thay đổi gì).
            # StyleCLIP không thấy làm điều này, đây là lựa chọn thêm của bài này.
            nn.init.zeros_(self.output_layer.weight)
            nn.init.zeros_(self.output_layer.bias)
 
    def forward(self, w_group, cond):
        num_layers_in_group = w_group.shape[2]
 
        # Chuẩn hóa w
        w_normalized = self.pixel_norm(w_group)                      # (B, M, G, 512)
 
        # Lặp điều kiện sang từng lớp trong nhóm rồi nối với w
        cond_expanded = cond.unsqueeze(2)                            # (B, M, 1, C)
        cond_expanded = cond_expanded.expand(-1, -1, num_layers_in_group, -1)  # (B, M, G, C)
        x = torch.cat([w_normalized, cond_expanded], dim=-1)         # (B, M, G, 512 + C)
 
        # Các khối ẩn
        x = self.hidden(x)                                           # (B, M, G, hidden)
 
        # Lớp ra
        delta = self.output_layer(x)                                 # (B, M, G, 512)
        return delta




class CounterfactualMapper(nn.Module):
    def __init__(self, num_classes=3, num_layers=14, num_hypotheses=3, noise_dim=64, class_embedding_dim=64, hidden_dim=512,
                num_hidden_layers=3, use_coarse=True, use_medium=True, use_fine=True, zero_init_last_layer=True):
        super().__init__()
 
        self.num_layers = num_layers
        self.num_hypotheses = num_hypotheses
        self.noise_dim = noise_dim
 
        # Điều kiện lớp đích: bảng embedding học được, mỗi lớp một vector.
        self.class_embedding = nn.Embedding(num_classes, class_embedding_dim)
 
        # Số chiều của mã điều kiện: embedding lớp đích nối với nhiễu.
        cond_dim = class_embedding_dim + noise_dim
 
        # Ranh giới các nhóm lớp [:4], [4:8], [8:]
        self.coarse_range = (0, 4)
        self.medium_range = (4, 8)
        self.fine_range = (8, num_layers)
 
        self.use_coarse = use_coarse
        self.use_medium = use_medium
        self.use_fine = use_fine
 
        # Chỉ tạo MLP cho nhóm được bật.
        if use_coarse:
            self.coarse_mapper = GroupMapper(
                cond_dim=cond_dim, hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                zero_init_last_layer=zero_init_last_layer,
            )
        if use_medium:
            self.medium_mapper = GroupMapper(
                cond_dim=cond_dim, hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                zero_init_last_layer=zero_init_last_layer,
            )
        if use_fine:
            self.fine_mapper = GroupMapper(
                cond_dim=cond_dim, hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                zero_init_last_layer=zero_init_last_layer,
            )
 
    def build_condition(self, target_class, noise):
        # Embedding lớp đích
        class_vector = self.class_embedding(target_class)
        class_vector = class_vector.unsqueeze(1)
        class_vector = class_vector.expand(-1, self.num_hypotheses, -1)
 
        # Nối embedding lớp đích với nhiễu
        condition = torch.cat([class_vector, noise], dim=-1)
        return condition
 
    def forward(self, w, target_class, noise=None):
        batch_size, num_layers, w_dim = w.shape
        assert num_layers == self.num_layers, (
            f"Số lớp của w là {num_layers}, nhưng mapper được tạo với num_layers={self.num_layers}"
        )
 
        # Nhiễu epsilon: mỗi ảnh có M mẫu độc lập, mỗi mẫu tương ứng một giả thuyết.
        if noise is None:
            noise = torch.randn(
                batch_size, self.num_hypotheses, self.noise_dim,
                device=w.device, dtype=w.dtype,
            )
 
        condition = self.build_condition(target_class, noise)  # (B, M, C)
 
        # Lặp w cho M giả thuyết: (B, L, 512) -> (B, M, L, 512)
        w_repeated = w.unsqueeze(1).expand(-1, self.num_hypotheses, -1, -1)
 
        # Tách w theo ba nhóm lớp
        c0, c1 = self.coarse_range
        m0, m1 = self.medium_range
        f0, f1 = self.fine_range
        w_coarse = w_repeated[:, :, c0:c1, :]
        w_medium = w_repeated[:, :, m0:m1, :]
        w_fine = w_repeated[:, :, f0:f1, :]
 
        # Từng nhóm: nếu bật thì qua MLP, nếu tắt thì delta = 0
        if self.use_coarse:
            delta_coarse = self.coarse_mapper(w_coarse, condition)
        else:
            delta_coarse = torch.zeros_like(w_coarse)
 
        if self.use_medium:
            delta_medium = self.medium_mapper(w_medium, condition)
        else:
            delta_medium = torch.zeros_like(w_medium)
 
        if self.use_fine:
            delta_fine = self.fine_mapper(w_fine, condition)
        else:
            delta_fine = torch.zeros_like(w_fine)
 
        # Nối lại theo chiều lớp (dim=2) -> (B, M, L, 512)
        delta = torch.cat([delta_coarse, delta_medium, delta_fine], dim=2)
        return delta


def apply_delta(w, delta, scale=0.1):
    w_expanded = w.unsqueeze(1)         # (B, 1, L, 512)
    w_hat = w_expanded + scale * delta  # (B, M, L, 512)
    return w_hat