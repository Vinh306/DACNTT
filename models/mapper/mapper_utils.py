"""
Các hàm dùng chung cho train.py và estimate_d.py.

Nội dung:
    1. Vá op CUDA của StyleGAN2 trong repo ReStyle (giống notebook ReStyle-e4e của bạn).
    2. Nạp ReStyle-e4e từ checkpoint: checkpoint này chứa CẢ encoder lẫn decoder
       (StyleGAN2 định dạng rosinality), nên một file là đủ cho cả E và G.
    3. Đảo ảnh -> latent W+ (B, 14, 512) bằng vòng lặp residual 5 bước của ReStyle.
    4. Nạp classifier MobileNetV4 (timm) và bộ trích đặc trưng phi.
    5. Tải model từ Hugging Face Hub và đẩy kết quả huấn luyện lên Hub.

Lưu ý: đặt tên file là mapper_utils.py (không phải utils.py) để không trùng với
package `utils` của repo ReStyle khi cả hai cùng nằm trên sys.path.
"""

import os

# PyTorch >= 2.6 mặc định torch.load(weights_only=True) và không đọc được checkpoint
# ReStyle. Biến môi trường này ép weights_only=False cho các lệnh torch.load trong repo ReStyle
# (giống ENV_PREFIX trong notebook ReStyle của bạn). Checkpoint do chính bạn tạo nên đáng tin.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import random
import sys
from argparse import Namespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torchvision.transforms as T


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ----------------------------------------------------------------------------
# 0. Tiện ích nhỏ
# ----------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_images(root):
    """Liệt kê đệ quy mọi file ảnh dưới root, sắp xếp theo tên để kết quả ổn định."""
    paths = []
    for dir_path, _, file_names in os.walk(root):
        for file_name in file_names:
            if file_name.lower().endswith(IMAGE_EXTENSIONS):
                paths.append(os.path.join(dir_path, file_name))
    return sorted(paths)


def freeze(module):
    """Đóng băng module: eval() và không tính gradient cho tham số.
    Gradient vẫn chảy ngược QUA module tới đầu vào, đây là điều ta cần."""
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


# ----------------------------------------------------------------------------
# 1. Vá op CUDA của StyleGAN2 trong repo ReStyle (bản PyTorch thuần)
# ----------------------------------------------------------------------------
_FUSED_ACT_SRC = '''import torch
from torch import nn
import torch.nn.functional as F


class FusedLeakyReLU(nn.Module):
    def __init__(self, channel, negative_slope=0.2, scale=2 ** 0.5):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(channel))
        self.negative_slope = negative_slope
        self.scale = scale

    def forward(self, input):
        return fused_leaky_relu(input, self.bias, self.negative_slope, self.scale)


def fused_leaky_relu(input, bias, negative_slope=0.2, scale=2 ** 0.5):
    rest_dim = [1] * (input.ndim - bias.ndim - 1)
    return F.leaky_relu(input + bias.view(1, bias.shape[0], *rest_dim), negative_slope=negative_slope) * scale
'''

_UPFIRDN2D_SRC = '''import torch
from torch.nn import functional as F


def upfirdn2d(input, kernel, up=1, down=1, pad=(0, 0)):
    return upfirdn2d_native(input, kernel, up, up, down, down, pad[0], pad[1], pad[0], pad[1])


def upfirdn2d_native(input, kernel, up_x, up_y, down_x, down_y, pad_x0, pad_x1, pad_y0, pad_y1):
    _, channel, in_h, in_w = input.shape
    input = input.reshape(-1, in_h, in_w, 1)

    _, in_h, in_w, minor = input.shape
    kernel_h, kernel_w = kernel.shape

    out = input.view(-1, in_h, 1, in_w, 1, minor)
    out = F.pad(out, [0, 0, 0, up_x - 1, 0, 0, 0, up_y - 1])
    out = out.view(-1, in_h * up_y, in_w * up_x, minor)

    out = F.pad(out, [0, 0, max(pad_x0, 0), max(pad_x1, 0), max(pad_y0, 0), max(pad_y1, 0)])
    out = out[
        :,
        max(-pad_y0, 0): out.shape[1] - max(-pad_y1, 0),
        max(-pad_x0, 0): out.shape[2] - max(-pad_x1, 0),
        :,
    ]

    out = out.permute(0, 3, 1, 2)
    out = out.reshape([-1, 1, in_h * up_y + pad_y0 + pad_y1, in_w * up_x + pad_x0 + pad_x1])
    w = torch.flip(kernel, [0, 1]).view(1, 1, kernel_h, kernel_w)
    out = F.conv2d(out, w)
    out = out.reshape(
        -1,
        minor,
        in_h * up_y + pad_y0 + pad_y1 - kernel_h + 1,
        in_w * up_x + pad_x0 + pad_x1 - kernel_w + 1,
    )
    out = out.permute(0, 2, 3, 1)
    out = out[:, ::down_y, ::down_x, :]

    out_h = (in_h * up_y + pad_y0 + pad_y1 - kernel_h) // down_y + 1
    out_w = (in_w * up_x + pad_x0 + pad_x1 - kernel_w) // down_x + 1

    return out.view(-1, channel, out_h, out_w)
'''


def patch_restyle_ops(restyle_dir):
    """
    Repo ReStyle gốc biên dịch op CUDA lúc import (cần nvcc và CUDA_HOME), thường
    lỗi trên Kaggle. Hàm này thay hai file op bằng bản PyTorch thuần, giống hệt cell
    "Vá op CUDA" trong notebook ReStyle-e4e của bạn.

    Idempotent: chỉ ghi đè nếu file còn là bản gốc (có chứa 'cpp_extension').
    """
    op_dir = os.path.join(restyle_dir, "models", "stylegan2", "op")
    for file_name, source in (("fused_act.py", _FUSED_ACT_SRC), ("upfirdn2d.py", _UPFIRDN2D_SRC)):
        path = os.path.join(op_dir, file_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Không thấy {path}. --restyle_dir có đúng là thư mục restyle-encoder không?")
        with open(path, "r") as f:
            content = f.read()
        if "cpp_extension" in content:
            with open(path, "w") as f:
                f.write(source)
            print(f"[patch] Đã thay {file_name} bằng bản PyTorch thuần.")


def add_restyle_to_path(restyle_dir):
    restyle_dir = os.path.abspath(restyle_dir)
    if not os.path.isdir(os.path.join(restyle_dir, "models")):
        raise FileNotFoundError(
            f"{restyle_dir} không phải thư mục repo restyle-encoder (thiếu thư mục models/)."
        )
    if restyle_dir not in sys.path:
        sys.path.insert(0, restyle_dir)
    return restyle_dir


# ----------------------------------------------------------------------------
# 2. Nạp ReStyle-e4e: encoder E và decoder G (StyleGAN2) từ MỘT checkpoint
# ----------------------------------------------------------------------------
def load_restyle(restyle_dir, checkpoint_path, device, patch_ops=True):
    """
    Trả về (net, opts):
        net.encoder : encoder ReStyle-e4e (đầu vào 6 kênh)
        net.decoder : StyleGAN2 (rosinality), nhận W+ (B, 14, 512)
        net.latent_avg : (14, 512)
        net.face_pool  : AdaptiveAvgPool2d((256, 256))
    Toàn bộ mạng được đóng băng.
    """
    restyle_dir = add_restyle_to_path(restyle_dir)
    if patch_ops:
        patch_restyle_ops(restyle_dir)

    # Import trễ vì phải sau khi thêm restyle_dir vào sys.path
    from models.e4e import e4e
    from utils.model_utils import ENCODER_TYPES

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    opts_dict = dict(checkpoint["opts"])
    # Ghi đè các đường dẫn/thiết bị của máy lúc train bằng của máy hiện tại
    opts_dict["checkpoint_path"] = checkpoint_path
    opts_dict["device"] = str(device)
    opts = Namespace(**opts_dict)
    del checkpoint

    if opts.encoder_type in ENCODER_TYPES["pSp"]:
        from models.psp import pSp
        net = pSp(opts)
    else:
        net = e4e(opts)

    net.to(device)
    if getattr(net, "latent_avg", None) is None:
        raise RuntimeError("Checkpoint ReStyle không có latent_avg, không thể đảo ảnh.")
    net.latent_avg = net.latent_avg.to(device)
    freeze(net)
    return net, opts


def decode(decoder, w_plus):
    """
    Sinh ảnh từ W+ bằng decoder StyleGAN2 của ReStyle.
        w_plus: (N, 14, 512)  (hoặc (N, 512), decoder sẽ tự lặp lên 14 lớp)
    Trả về ảnh (N, 3, 256, 256) với giá trị xấp xỉ trong [-1, 1].
    randomize_noise=False: dùng noise cố định để kết quả tái lập được và các giả thuyết
    chỉ khác nhau do w, không do noise ngẫu nhiên của StyleGAN2.
    """
    images, _ = decoder([w_plus], input_is_latent=True, randomize_noise=False)
    return images


# ----------------------------------------------------------------------------
# 3. Đảo ảnh -> latent W+ bằng ReStyle (vòng lặp residual nhiều bước)
# ----------------------------------------------------------------------------
class ImagePathDataset(Dataset):
    """Đọc ảnh, resize 256, chuẩn hóa về [-1, 1] (đúng transform_inference của ReStyle)."""

    def __init__(self, paths, size=256):
        self.paths = paths
        self.transform = T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("RGB")
        return self.transform(image)


@torch.no_grad()
def get_average_image(net, device):
    """Ảnh tương ứng với latent trung bình, dùng làm 3 kênh sau của bước lặp đầu tiên.
    (Giống utils/inference_utils.py của ReStyle, nhưng không gán cứng .to('cuda').)"""
    avg_image = net(
        net.latent_avg.unsqueeze(0),
        input_code=True,
        randomize_noise=False,
        return_latents=False,
        average_code=True,
    )[0]
    return avg_image.to(device).float().detach()


@torch.no_grad()
def invert_batch(net, inputs, avg_image, n_iters):
    """
    Vòng lặp inversion của ReStyle (theo utils/inference_utils.run_on_batch):
        bước 0: đầu vào encoder = [ảnh, ảnh trung bình]  (6 kênh)
        bước t: đầu vào encoder = [ảnh, ảnh tái tạo của bước t-1]
    Mỗi bước dự đoán residual cộng vào latent của bước trước.
    Trả về latent cuối cùng (B, 14, 512).
    """
    y_hat, latent = None, None
    for iteration in range(n_iters):
        if iteration == 0:
            avg_batch = avg_image.unsqueeze(0).repeat(inputs.shape[0], 1, 1, 1)
            x_input = torch.cat([inputs, avg_batch], dim=1)
        else:
            x_input = torch.cat([inputs, y_hat], dim=1)

        y_hat, latent = net.forward(
            x_input,
            latent=latent,
            randomize_noise=False,
            return_latents=True,
            resize=False,
        )
        # Resize về 256 trước khi đưa vào bước kế tiếp (giống ReStyle)
        y_hat = net.face_pool(y_hat)
    return latent


@torch.no_grad()
def extract_latents(net, opts, image_paths, device, batch_size=8, num_workers=2):
    """Đảo toàn bộ danh sách ảnh -> tensor (N, 14, 512) trên CPU."""
    loader = DataLoader(
        ImagePathDataset(image_paths),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    avg_image = get_average_image(net, device)
    n_iters = int(getattr(opts, "n_iters_per_batch", 5))

    latents = []
    for batch in tqdm(loader, desc="Đảo ảnh -> W+"):
        batch = batch.to(device).float()
        latent = invert_batch(net, batch, avg_image, n_iters)
        latents.append(latent.detach().cpu())
    return torch.cat(latents, dim=0)


# ----------------------------------------------------------------------------
# 4. Classifier hộp đen (MobileNetV4, timm) và bộ trích đặc trưng phi
# ----------------------------------------------------------------------------
class Scorer(nn.Module):
    """
    Bọc classifier f và bộ trích đặc trưng phi.

    Đầu vào : ảnh từ StyleGAN2 trong khoảng [-1, 1], shape (N, 3, H, W)
    Đầu ra  : (logits, phi)
        logits : (N, C)  đầu ra của classifier
        phi    : (N, D)  vector đặc trưng

    Hai chế độ cho phi:
        extractor=None  -> phi = đặc trưng ngay trước lớp phân loại của CHÍNH classifier
                           (một lần forward cho cả logits và phi).
        extractor=model -> phi = đầu ra của một mạng khác (ví dụ MobileNetV4 ImageNet).
    """

    def __init__(self, classifier, extractor=None, image_size=256):
        super().__init__()
        self.classifier = classifier
        self.extractor = extractor
        self.image_size = image_size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def preprocess(self, images):
        # [-1, 1] -> [0, 1] -> chuẩn hóa ImageNet (đúng như lúc train classifier)
        x = ((images + 1.0) / 2.0).clamp(0.0, 1.0)
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size),
                              mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, images):
        x = self.preprocess(images)
        if self.extractor is None:
            feature_map = self.classifier.forward_features(x)
            phi = self.classifier.forward_head(feature_map, pre_logits=True)
            logits = self.classifier.forward_head(feature_map)
        else:
            logits = self.classifier(x)
            phi = self.extractor(x)
        return logits, phi


def load_classifier(checkpoint_path, model_name, device):
    """Nạp classifier theo đúng định dạng checkpoint trong notebook MobileNetV4 của bạn
    (khóa 'model_state_dict' và 'class_to_idx')."""
    import timm

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_to_idx = checkpoint["class_to_idx"]
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]

    model = timm.create_model(model_name, pretrained=False, num_classes=len(class_names), in_chans=3)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    freeze(model)
    return model, class_names


def build_scorer(classifier_checkpoint, classifier_name, feature_extractor, image_size, device):
    """
    feature_extractor:
        "classifier"       : phi = đặc trưng của chính classifier (hộp đen).
        "timm:<tên model>" : phi = đặc trưng (đã pool) của model timm pretrained ImageNet,
                             ví dụ "timm:mobilenetv4_conv_small" hoặc "timm:resnet18".
    """
    classifier, class_names = load_classifier(classifier_checkpoint, classifier_name, device)

    extractor = None
    if feature_extractor != "classifier":
        if not feature_extractor.startswith("timm:"):
            raise ValueError("--feature_extractor phải là 'classifier' hoặc 'timm:<tên model>'")
        import timm
        extractor_name = feature_extractor[len("timm:"):]
        extractor = timm.create_model(extractor_name, pretrained=True, num_classes=0)
        extractor.to(device)
        freeze(extractor)

    scorer = Scorer(classifier, extractor, image_size=image_size).to(device)
    freeze(scorer)
    return scorer, class_names


# ----------------------------------------------------------------------------
# 5. Hugging Face Hub
# ----------------------------------------------------------------------------
def resolve_checkpoint(local_path, repo_id, filename, suffix, token=None, what="checkpoint"):
    """
    Trả về đường dẫn file cục bộ của checkpoint.
        - Có local_path        -> dùng luôn.
        - Có filename          -> tải đúng file đó từ repo_id.
        - Không có filename    -> tìm trong repo các file kết thúc bằng `suffix`,
                                  lấy file cuối theo thứ tự chữ cái (giống notebook của bạn).
    """
    if local_path:
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"Không thấy {what}: {local_path}")
        return local_path

    from huggingface_hub import hf_hub_download, list_repo_files

    if filename is None:
        files = [f for f in list_repo_files(repo_id, repo_type="model", token=token) if f.endswith(suffix)]
        if not files:
            raise FileNotFoundError(f"Repo {repo_id} không có file nào kết thúc bằng '{suffix}' ({what}).")
        filename = sorted(files)[-1]
    print(f"[hub] Tải {what}: {repo_id}/{filename}")
    return hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model", token=token)


class HubUploader:
    """Đẩy checkpoint/log lên Hugging Face Hub. Nếu repo_id là None thì mọi lệnh là no-op."""

    def __init__(self, repo_id, token=None, path_in_repo="mapper-training-runs"):
        self.repo_id = repo_id
        self.path_in_repo = path_in_repo
        self.api = None
        if repo_id:
            from huggingface_hub import HfApi, create_repo, login
            if token:
                login(token=token)
            create_repo(repo_id, repo_type="model", exist_ok=True, token=token)
            self.api = HfApi(token=token)
            print(f"[hub] Repo đích: https://huggingface.co/{repo_id}")

    def upload_file(self, local_path, relative_path):
        if self.api is None:
            return
        try:
            self.api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=f"{self.path_in_repo}/{relative_path}",
                repo_id=self.repo_id,
                repo_type="model",
            )
        except Exception as error:  # không để lỗi mạng làm hỏng buổi train
            print(f"[hub] Lỗi khi upload {local_path}: {error}")

    def upload_folder(self, local_dir, relative_dir, ignore_patterns=None):
        if self.api is None:
            return
        try:
            self.api.upload_folder(
                folder_path=local_dir,
                repo_id=self.repo_id,
                repo_type="model",
                path_in_repo=f"{self.path_in_repo}/{relative_dir}",
                ignore_patterns=ignore_patterns,
            )
            print(f"[hub] Đã đồng bộ {local_dir} lên {self.repo_id}")
        except Exception as error:
            print(f"[hub] Lỗi khi upload thư mục {local_dir}: {error}")


# ----------------------------------------------------------------------------
# 6. Dùng cho infer_mapper.py và evaluate_mapper.py
# ----------------------------------------------------------------------------
def make_restyle_id(args):
    """Chuỗi nhận diện checkpoint ReStyle, dùng để kiểm tra cache latent còn hợp lệ không.
    Phải giống cách train.py tạo ra (restyle_id) thì mới dùng chung được cache."""
    return args.restyle_ckpt or f"{args.restyle_hf_repo}/{args.restyle_hf_file or 'best_model.pt(auto)'}"


def get_or_extract_latents(net, opts, split_dir, cache_path, restyle_id, device,
                           limit=None, batch_size=8, num_workers=2, recompute=False):
    """
    Trả về (latents (N, 14, 512), paths) của các ảnh trong split_dir, theo thứ tự list_images().

    Dùng cache nếu có và còn hợp lệ (cùng checkpoint ReStyle, cùng số ảnh), nếu không thì đảo
    ảnh bằng ReStyle. Chỉ ghi cache khi đảo đủ cả split (không dùng --max_images).
    """
    paths = list_images(split_dir)
    if not paths:
        raise FileNotFoundError(f"Không có ảnh nào trong {split_dir}")

    if os.path.exists(cache_path) and not recompute:
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cache.get("restyle_id") == restyle_id and len(cache["w"]) == len(paths):
            print(f"[latents] Dùng cache {cache_path} ({len(paths)} ảnh)")
            n = limit or len(paths)
            return cache["w"][:n], paths[:n]
        print("[latents] Cache không khớp (khác checkpoint ReStyle hoặc khác số ảnh), đảo lại.")

    selected = paths[:limit] if limit else paths
    w = extract_latents(net, opts, selected, device, batch_size, num_workers)
    if not limit:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save({"w": w, "paths": paths, "restyle_id": restyle_id}, cache_path)
        print(f"[latents] Đã lưu cache {cache_path}")
    return w, selected


def load_mapper(checkpoint_path, device, num_layers, num_hypotheses=None, delta_scale=None):
    """
    Dựng lại CounterfactualMapper từ checkpoint do train.py lưu (đọc cấu hình trong ckpt['opts']).

    Trả về: (mapper, class_names, delta_scale, train_opts)
    Mapper không có tham số phụ thuộc số giả thuyết M, nên có thể đổi M lúc suy luận.
    """
    from mapper import CounterfactualMapper

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    train_opts = checkpoint["opts"]
    class_names = checkpoint["class_names"]

    mapper = CounterfactualMapper(
        num_classes=len(class_names),
        num_layers=num_layers,
        num_hypotheses=train_opts["num_hypotheses"],
        noise_dim=train_opts["noise_dim"],
        class_embedding_dim=train_opts["class_embedding_dim"],
        hidden_dim=train_opts["hidden_dim"],
        num_hidden_layers=train_opts["num_hidden_layers"],
        use_coarse=not train_opts["no_coarse"],
        use_medium=not train_opts["no_medium"],
        use_fine=not train_opts["no_fine"],
        zero_init_last_layer=not train_opts["no_zero_init"],
    )
    mapper.load_state_dict(checkpoint["mapper"])
    mapper.to(device)
    freeze(mapper)

    if num_hypotheses is not None:
        mapper.num_hypotheses = num_hypotheses
    scale = delta_scale if delta_scale is not None else train_opts["delta_scale"]
    print(f"[mapper] Đã nạp checkpoint (bước {checkpoint.get('step')}), "
          f"M={mapper.num_hypotheses}, delta_scale={scale}")
    return mapper, class_names, scale, train_opts