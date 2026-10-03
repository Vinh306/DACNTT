"""
Khai báo tham số dòng lệnh cho train.py và estimate_d.py.

File này chỉ dùng argparse (không import torch) nên `--help` chạy tức thì.
Các tham số dùng chung (model ReStyle, classifier, bộ trích đặc trưng phi, seed, thiết bị)
được khai báo một lần trong add_shared_args() để hai script luôn khớp nhau.
Lưu ý: tránh đặt tên file là options.py vì repo ReStyle có package `options`.
"""

import argparse


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Hiển thị giá trị mặc định trong --help và giữ nguyên xuống dòng của phần mô tả."""


# Các luật chọn d* mà estimate_d.py hỗ trợ (tên khóa trong phần gợi ý)
D_STAR_RULES = (
    "mean",
    "mean_minus_1std",
    "mean_minus_2std",
    "pair_p10",
    "pair_p05",
    "nearest_median",
)


def add_shared_args(parser):
    """Các tham số dùng chung cho train.py và estimate_d.py."""
    group = parser.add_argument_group("Encoder + StyleGAN2 (ReStyle-e4e)")
    group.add_argument("--restyle_dir", type=str, required=True,
                       help="Đường dẫn repo restyle-encoder đã clone (để import models.e4e).")
    group.add_argument("--restyle_ckpt", type=str, default=None,
                       help="Checkpoint ReStyle cục bộ (best_model.pt). Bỏ trống = tải từ Hugging Face.")
    group.add_argument("--restyle_hf_repo", type=str, default="dacntt-kltn/restyle-e4e-skin-lesion-ham10000",
                       help="Repo Hugging Face chứa checkpoint ReStyle-e4e.")
    group.add_argument("--restyle_hf_file", type=str, default=None,
                       help="Đường dẫn file trong repo. Bỏ trống = tự chọn best_model.pt mới nhất.")
    group.add_argument("--no_patch_ops", action="store_true",
                       help="Không vá op CUDA của StyleGAN2 trong repo ReStyle (mặc định là có vá).")

    group = parser.add_argument_group("Classifier hộp đen và bộ trích đặc trưng phi")
    group.add_argument("--classifier_ckpt", type=str, default=None,
                       help="Checkpoint classifier cục bộ (best.pth). Bỏ trống = tải từ Hugging Face.")
    group.add_argument("--classifier_hf_repo", type=str, default="dacntt-kltn/mobilenetv4-ham10000")
    group.add_argument("--classifier_hf_file", type=str,
                       default="checkpoints/mobilenetv4_small_skin_lesion_finetune_2/best.pth")
    group.add_argument("--classifier_name", type=str, default="mobilenetv4_conv_small",
                       help="Tên kiến trúc timm của classifier.")
    group.add_argument("--feature_extractor", type=str, default="classifier",
                       help="phi: 'classifier' = đặc trưng của chính classifier (hộp đen), hoặc "
                            "'timm:<tên>' = model timm pretrained, ví dụ timm:mobilenetv4_conv_small. "
                            "Phải giống nhau giữa estimate_d.py và train.py.")
    group.add_argument("--image_size", type=int, default=256, help="Kích thước ảnh đưa vào classifier/phi.")

    group = parser.add_argument_group("Chung")
    group.add_argument("--hf_token", type=str, default=None, help="Mặc định lấy từ biến môi trường HF_TOKEN.")
    group.add_argument("--seed", type=int, default=0)
    group.add_argument("--device", type=str, default="cuda")


# ----------------------------------------------------------------------------
# train.py
# ----------------------------------------------------------------------------
def build_train_parser(description=None):
    parser = argparse.ArgumentParser(description=description, formatter_class=HelpFormatter)

    group = parser.add_argument_group("Dữ liệu và đầu ra")
    group.add_argument("--data_dir", type=str, required=True,
                       help="Thư mục gốc chứa train/ và test/ (mỗi thư mục có thư mục con theo nhãn).")
    group.add_argument("--out_dir", type=str, default="./runs",
                       help="Thư mục gốc lưu kết quả. Kết quả nằm trong <out_dir>/<name>/.")
    group.add_argument("--name", type=str, default="mapper_v1", help="Tên lần chạy (thí nghiệm).")
    group.add_argument("--latents_dir", type=str, default=None,
                       help="Thư mục cache latent W+. Mặc định: <out_dir>/<name>/latents.")
    group.add_argument("--recompute_latents", action="store_true",
                       help="Bỏ qua cache, đảo lại toàn bộ ảnh sang W+.")
    group.add_argument("--max_train_images", type=int, default=None,
                       help="Chỉ dùng N ảnh train đầu tiên (để thử overfit nhanh, ví dụ 32).")
    group.add_argument("--max_test_images", type=int, default=None, help="Chỉ dùng N ảnh test đầu tiên.")
    group.add_argument("--encode_batch_size", type=int, default=8, help="Batch size khi đảo ảnh sang W+.")

    add_shared_args(parser)

    group = parser.add_argument_group("Mapper F")
    group.add_argument("--num_hypotheses", type=int, default=3, help="Số giả thuyết M cho mỗi ảnh.")
    group.add_argument("--noise_dim", type=int, default=64, help="Số chiều của nhiễu epsilon.")
    group.add_argument("--class_embedding_dim", type=int, default=64, help="Số chiều embedding lớp đích.")
    group.add_argument("--hidden_dim", type=int, default=512)
    group.add_argument("--num_hidden_layers", type=int, default=3, help="Số khối FC+LeakyReLU trong mỗi MLP.")
    group.add_argument("--no_coarse", action="store_true", help="Tắt mapper nhóm lớp coarse (0-3).")
    group.add_argument("--no_medium", action="store_true", help="Tắt mapper nhóm lớp medium (4-7).")
    group.add_argument("--no_fine", action="store_true", help="Tắt mapper nhóm lớp fine (8-13).")
    group.add_argument("--no_zero_init", action="store_true", help="Không khởi tạo lớp ra bằng 0.")
    group.add_argument("--delta_scale", type=float, default=0.1, help="Hệ số nhân delta: w_hat = w + scale*delta.")

    group = parser.add_argument_group("Loss")
    group.add_argument("--d_star", type=float, required=True,
                       help="Ngưỡng d* của L_sim, tính trong không gian phi. Chọn bằng estimate_d.py "
                            "(cùng --feature_extractor!).")
    group.add_argument("--lambda_target", type=float, default=1.0)
    group.add_argument("--lambda_sim", type=float, default=1.0)
    group.add_argument("--lambda_div", type=float, default=0.1,
                       help="L_div theo công thức gốc không bị chặn dưới, nên để nhỏ và theo dõi 'pair_sq_dist'.")
    group.add_argument("--div_margin", type=float, default=0.0,
                       help="Nếu > 0: L_div = sum max(0, margin - ||.||^2) (bị chặn). 0 = đúng công thức gốc.")
    group.add_argument("--target_min_confidence", type=float, default=0.0,
                       help="Nếu > 0: ngừng đẩy L_target khi f_k đạt ngưỡng này (ví dụ 0.9). 0 = đúng công thức gốc.")

    group = parser.add_argument_group("Tối ưu")
    group.add_argument("--lr", type=float, default=1e-4)
    group.add_argument("--weight_decay", type=float, default=0.0)
    group.add_argument("--grad_clip", type=float, default=0.0, help="Cắt chuẩn gradient. 0 = tắt.")
    group.add_argument("--batch_size", type=int, default=4,
                       help="Số ảnh gốc mỗi batch. Mỗi bước G chạy batch_size*num_hypotheses ảnh.")
    group.add_argument("--test_batch_size", type=int, default=4)
    group.add_argument("--max_steps", type=int, default=5000)
    group.add_argument("--workers", type=int, default=2)

    group = parser.add_argument_group("Log và checkpoint")
    group.add_argument("--log_interval", type=int, default=50)
    group.add_argument("--val_interval", type=int, default=500)
    group.add_argument("--val_batches", type=int, default=50, help="Số batch dùng để validate.")
    group.add_argument("--save_interval", type=int, default=1000)
    group.add_argument("--image_interval", type=int, default=500, help="Lưu lưới ảnh mỗi N bước.")
    group.add_argument("--resume", type=str, default=None, help="Đường dẫn checkpoint cục bộ để train tiếp.")
    group.add_argument("--resume_from_hub", action="store_true",
                       help="Train tiếp từ latest.pt của cùng --name trên --hf_repo.")

    group = parser.add_argument_group("Đẩy lên Hugging Face")
    group.add_argument("--hf_repo", type=str, default=None,
                       help="Repo đích để đẩy checkpoint. Bỏ trống = không đẩy.")
    group.add_argument("--hf_path_in_repo", type=str, default="mapper-training-runs")
    return parser


# ----------------------------------------------------------------------------
# estimate_d.py
# ----------------------------------------------------------------------------
def build_estimate_d_parser(description=None):
    parser = argparse.ArgumentParser(description=description, formatter_class=HelpFormatter)

    add_shared_args(parser)

    group = parser.add_argument_group("Lấy mẫu")
    group.add_argument("--source", type=str, default="prior", choices=["prior", "latents"],
                       help="prior: lấy mẫu z -> w bằng mapping network của StyleGAN2 (như notebook). "
                            "latents: dùng W+ của ảnh thật đã đảo (cần --latents_path).")
    group.add_argument("--latents_path", type=str, default=None,
                       help="File train_latents.pt do train.py tạo (dùng khi --source latents).")
    group.add_argument("--n_samples", type=int, default=3000,
                       help="Số mẫu. Ma trận khoảng cách N x N nên đừng đặt quá lớn (vài nghìn là đủ).")
    group.add_argument("--batch_size", type=int, default=16, help="Batch size khi sinh ảnh.")

    group = parser.add_argument_group("Chọn d*")
    group.add_argument("--rule", type=str, default="mean_minus_2std", choices=D_STAR_RULES,
                       help="Luật chọn d* từ thống kê khoảng cách trong không gian phi.")
    group.add_argument("--out_json", type=str, default="d_stats.json",
                       help="File JSON lưu thống kê, các gợi ý và d* đã chọn.")
    return parser


# ----------------------------------------------------------------------------
# Dùng chung cho infer_mapper.py và evaluate_mapper.py
# ----------------------------------------------------------------------------
def add_mapper_checkpoint_args(parser):
    """Khai báo nơi lấy checkpoint của mapper đã train."""
    group = parser.add_argument_group("Checkpoint mapper đã train")
    group.add_argument("--mapper_ckpt", type=str, default=None,
                       help="Checkpoint mapper cục bộ (best_model.pt / latest.pt). Bỏ trống = tải từ Hugging Face.")
    group.add_argument("--mapper_hf_repo", type=str, default="dacntt-kltn/counterfactual-mapper-ham10000")
    group.add_argument("--mapper_hf_file", type=str,
                       default="mapper-training-runs/mapper_v1/checkpoints/latest.pt",
                       help="Đường dẫn file trong repo mapper: <hf_path_in_repo>/<name>/checkpoints/<file>.pt")
    group.add_argument("--num_hypotheses", type=int, default=None,
                       help="Số phản thực mỗi ảnh. Mặc định lấy từ checkpoint (số lúc train).")
    group.add_argument("--delta_scale", type=float, default=None,
                       help="Hệ số nhân delta. Mặc định lấy từ checkpoint.")


# ----------------------------------------------------------------------------
# infer_mapper.py
# ----------------------------------------------------------------------------
def build_infer_parser(description=None):
    parser = argparse.ArgumentParser(description=description, formatter_class=HelpFormatter)

    group = parser.add_argument_group("Ảnh đầu vào")
    group.add_argument("--images", type=str, nargs="+", required=True,
                       help="Một hoặc nhiều đường dẫn ảnh cần tạo phản thực.")
    group.add_argument("--target_class", type=str, default=None,
                       help="Lớp đích (tên hoặc chỉ số). Bỏ trống = tạo phản thực cho TẤT CẢ lớp khác "
                            "lớp mà classifier dự đoán trên ảnh gốc.")
    group.add_argument("--out_dir", type=str, default="./infer_results",
                       help="Thư mục lưu hình và file JSON kết quả.")
    group.add_argument("--show", action="store_true", help="Hiện hình bằng plt.show() (ngoài notebook).")

    add_shared_args(parser)
    add_mapper_checkpoint_args(parser)
    return parser


# ----------------------------------------------------------------------------
# evaluate_mapper.py
# ----------------------------------------------------------------------------
def build_eval_parser(description=None):
    parser = argparse.ArgumentParser(description=description, formatter_class=HelpFormatter)

    group = parser.add_argument_group("Dữ liệu")
    group.add_argument("--data_dir", type=str, required=True,
                       help="Thư mục gốc chứa train/ và test/ (giống train.py).")
    group.add_argument("--eval_split", type=str, default="test",
                       help="Tập ảnh gốc dùng để tạo phản thực.")
    group.add_argument("--ref_split", type=str, default="train",
                       help="Tập ảnh THẬT dùng làm tham chiếu cho FID và Rarity Score.")
    group.add_argument("--max_images", type=int, default=None, help="Chỉ đánh giá N ảnh gốc đầu tiên.")
    group.add_argument("--ref_max_images", type=int, default=None, help="Chỉ dùng N ảnh tham chiếu đầu tiên.")
    group.add_argument("--latents_dir", type=str, default=None,
                       help="Thư mục cache latent W+ (có thể trỏ tới thư mục latents của train.py để dùng lại). "
                            "Mặc định: <out_dir>/latents.")
    group.add_argument("--recompute_latents", action="store_true", help="Bỏ qua cache, đảo lại ảnh sang W+.")
    group.add_argument("--batch_size", type=int, default=8, help="Số ảnh gốc mỗi batch.")
    group.add_argument("--workers", type=int, default=2)
    group.add_argument("--out_dir", type=str, default="./eval_results")
    group.add_argument("--out_json", type=str, default="eval_metrics.json",
                       help="Tên file JSON lưu kết quả (nằm trong --out_dir).")

    group = parser.add_argument_group("Tham số của các chỉ số")
    group.add_argument("--cv_tau", type=float, default=0.8,
                       help="Ngưỡng tau của Counterfactual Validity (theo tài liệu: 0.8).")
    group.add_argument("--cv_norm", type=str, default="l2", choices=["l2", "l1"],
                       help="Chuẩn dùng cho ||f(x) - f(x_c)|| trên vector xác suất của classifier.")
    group.add_argument("--rarity_k", type=int, default=5,
                       help="Số láng giềng gần nhất k của Rarity Score (tài liệu không nêu giá trị).")

    add_shared_args(parser)
    add_mapper_checkpoint_args(parser)
    return parser