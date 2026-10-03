"""
Huấn luyện mạng mapper F (CounterfactualMapper) sinh nhiều giả thuyết ảnh phản thực.

Luồng xử lý mỗi bước:
    w (B,14,512)  ── G ──> x_rec = G(w)                      (ảnh gốc "x" dùng cho L_sim)
    x_rec ── classifier ──> lớp hiện tại; chọn lớp đích k != lớp hiện tại
    delta = F(w, k)                                          (B, M, 14, 512)
    w_hat = w + delta_scale * delta                          (B, M, 14, 512)
    x_hat = G(w_hat)                                         (B*M ảnh phản thực)
    (logits, phi) = classifier/phi (x_hat)
    loss = lambda_t * L_target + lambda_s * L_sim + lambda_d * L_div
Chỉ tham số của F được cập nhật. E, G, classifier, phi đều bị đóng băng.

Dữ liệu: ảnh trong <data_dir>/train và <data_dir>/test (cấu trúc giống notebook train
classifier, thư mục con theo nhãn). Ảnh được đảo sang W+ bằng ReStyle-e4e MỘT lần rồi
lưu cache, các lần chạy sau dùng lại.

Ví dụ:
    python train.py --data_dir /kaggle/working/datasets/ham10000_skin \\
        --restyle_dir /kaggle/working/restyle-encoder --d_star 5.0 --hf_repo user/ten-repo
"""

import argparse
import json
import os
import time


# Tham số dòng lệnh
class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=HelpFormatter,
    )

    # --- dữ liệu và đầu ra ---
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

    # --- model đã huấn luyện sẵn ---
    group = parser.add_argument_group("Encoder + StyleGAN2 (ReStyle-e4e)")
    group.add_argument("--restyle_dir", type=str, required=True,
                       help="Đường dẫn repo restyle-encoder đã clone (để import models.e4e).")
    group.add_argument("--restyle_ckpt", type=str, default=None,
                       help="Checkpoint ReStyle cục bộ (best_model.pt). Nếu bỏ trống sẽ tải từ Hugging Face.")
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
                            "'timm:<tên>' = model timm pretrained, ví dụ timm:mobilenetv4_conv_small.")
    group.add_argument("--image_size", type=int, default=256, help="Kích thước ảnh đưa vào classifier/phi.")

    # --- mapper ---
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

    # --- loss ---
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

    # --- tối ưu ---
    group = parser.add_argument_group("Tối ưu")
    group.add_argument("--lr", type=float, default=1e-4)
    group.add_argument("--weight_decay", type=float, default=0.0)
    group.add_argument("--grad_clip", type=float, default=0.0, help="Cắt chuẩn gradient. 0 = tắt.")
    group.add_argument("--batch_size", type=int, default=4,
                       help="Số ảnh gốc mỗi batch. Mỗi bước G chạy batch_size*num_hypotheses ảnh.")
    group.add_argument("--test_batch_size", type=int, default=4)
    group.add_argument("--max_steps", type=int, default=5000)
    group.add_argument("--workers", type=int, default=2)
    group.add_argument("--seed", type=int, default=0)
    group.add_argument("--device", type=str, default="cuda")

    # --- log / lưu ---
    group = parser.add_argument_group("Log và checkpoint")
    group.add_argument("--log_interval", type=int, default=50)
    group.add_argument("--val_interval", type=int, default=500)
    group.add_argument("--val_batches", type=int, default=50, help="Số batch dùng để validate.")
    group.add_argument("--save_interval", type=int, default=1000)
    group.add_argument("--image_interval", type=int, default=500, help="Lưu lưới ảnh mỗi N bước.")
    group.add_argument("--resume", type=str, default=None, help="Đường dẫn checkpoint cục bộ để train tiếp.")
    group.add_argument("--resume_from_hub", action="store_true",
                       help="Train tiếp từ latest.pt của cùng --name trên --hf_repo.")

    # --- Hugging Face ---
    group = parser.add_argument_group("Đẩy lên Hugging Face")
    group.add_argument("--hf_repo", type=str, default=None,
                       help="Repo đích để đẩy checkpoint. Bỏ trống = không đẩy.")
    group.add_argument("--hf_token", type=str, default=None, help="Mặc định lấy từ biến môi trường HF_TOKEN.")
    group.add_argument("--hf_path_in_repo", type=str, default="mapper-training-runs")
    return parser


# Bộ tính trung bình chạy cho các số liệu log
class RunningMean:
    def __init__(self):
        self.sums, self.count = {}, 0

    def update(self, logs):
        for key, value in logs.items():
            self.sums[key] = self.sums.get(key, 0.0) + float(value)
        self.count += 1

    def mean(self):
        return {key: value / max(self.count, 1) for key, value in self.sums.items()}

    def reset(self):
        self.sums, self.count = {}, 0


def format_logs(logs):
    return "  ".join(f"{key}={value:.4f}" for key, value in logs.items())


# Chương trình chính
def run(args):
    # Import nặng đặt ở đây để `--help` chạy nhanh và không cần cài đủ thư viện.
    import torch
    import torchvision
    from torch.utils.data import DataLoader, TensorDataset

    import mapper_utils as U
    from losses import compute_counterfactual_losses
    from mapper import CounterfactualMapper, apply_delta

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    U.set_seed(args.seed)

    exp_dir = os.path.join(args.out_dir, args.name)
    checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    image_dir = os.path.join(exp_dir, "images")
    for directory in (exp_dir, checkpoint_dir, image_dir):
        os.makedirs(directory, exist_ok=True)
    latents_dir = args.latents_dir or os.path.join(exp_dir, "latents")
    os.makedirs(latents_dir, exist_ok=True)

    with open(os.path.join(exp_dir, "opt.json"), "w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if args.resume_from_hub and not args.hf_repo:
        raise ValueError("--resume_from_hub cần --hf_repo.")
    uploader = U.HubUploader(args.hf_repo, token=hf_token, path_in_repo=args.hf_path_in_repo)

    #  1. nạp E, G, classifier 
    restyle_ckpt = U.resolve_checkpoint(
        args.restyle_ckpt, args.restyle_hf_repo, args.restyle_hf_file,
        suffix="best_model.pt", token=hf_token, what="ReStyle-e4e",
    )
    classifier_ckpt = U.resolve_checkpoint(
        args.classifier_ckpt, args.classifier_hf_repo, args.classifier_hf_file,
        suffix="best.pth", token=hf_token, what="classifier",
    )
    net, restyle_opts = U.load_restyle(args.restyle_dir, restyle_ckpt, device, patch_ops=not args.no_patch_ops)
    decoder = net.decoder
    scorer, class_names = U.build_scorer(
        classifier_ckpt, args.classifier_name, args.feature_extractor, args.image_size, device
    )
    num_classes = len(class_names)
    print(f"Các lớp của classifier (chỉ số -> tên): {dict(enumerate(class_names))}")
    print(f"Bộ trích đặc trưng phi: {args.feature_extractor}")

    # 2. latent W+ của ảnh train/test 
    restyle_id = args.restyle_ckpt or f"{args.restyle_hf_repo}/{args.restyle_hf_file or 'best_model.pt(auto)'}"

    def get_latents(split, limit):
        cache_path = os.path.join(latents_dir, f"{split}_latents.pt")
        if os.path.exists(cache_path) and not args.recompute_latents:
            cache = torch.load(cache_path, map_location="cpu", weights_only=False)
            if cache.get("restyle_id") == restyle_id:
                print(f"[latents] Dùng cache {cache_path} ({len(cache['w'])} ảnh)")
                w = cache["w"]
                return w[:limit] if limit else w
            print("[latents] Cache được tạo từ checkpoint ReStyle khác, đảo lại.")

        paths = U.list_images(os.path.join(args.data_dir, split))
        if not paths:
            raise FileNotFoundError(f"Không có ảnh nào trong {os.path.join(args.data_dir, split)}")
        if limit:
            paths = paths[:limit]
        w = U.extract_latents(net, restyle_opts, paths, device, args.encode_batch_size, args.workers)
        if not limit:  # chỉ lưu cache khi đã đảo đủ cả split
            torch.save({"w": w, "paths": paths, "restyle_id": restyle_id}, cache_path)
            print(f"[latents] Đã lưu cache {cache_path}")
        return w

    train_w = get_latents("train", args.max_train_images)
    test_w = get_latents("test", args.max_test_images)
    num_layers = train_w.shape[1]
    print(f"Latent train: {tuple(train_w.shape)} | test: {tuple(test_w.shape)}")

    train_loader = DataLoader(
        TensorDataset(train_w), batch_size=args.batch_size, shuffle=True,
        num_workers=0, drop_last=len(train_w) >= args.batch_size,
    )
    test_loader = DataLoader(
        TensorDataset(test_w), batch_size=args.test_batch_size, shuffle=False,
        num_workers=0, drop_last=False,
    )

    #  3. mapper F + optimizer 
    mapper = CounterfactualMapper(
        num_classes=num_classes,
        num_layers=num_layers,
        num_hypotheses=args.num_hypotheses,
        noise_dim=args.noise_dim,
        class_embedding_dim=args.class_embedding_dim,
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.num_hidden_layers,
        use_coarse=not args.no_coarse,
        use_medium=not args.no_medium,
        use_fine=not args.no_fine,
        zero_init_last_layer=not args.no_zero_init,
    ).to(device)
    optimizer = torch.optim.Adam(mapper.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"Số tham số mapper: {sum(p.numel() for p in mapper.parameters()):,}")

    step, best_val_loss = 0, None
    resume_path = args.resume
    if args.resume_from_hub:
        resume_path = U.resolve_checkpoint(
            None, args.hf_repo, f"{args.hf_path_in_repo}/{args.name}/checkpoints/latest.pt",
            suffix="latest.pt", token=hf_token, what="checkpoint mapper (resume)",
        )
    if resume_path:
        state = torch.load(resume_path, map_location=device, weights_only=False)
        mapper.load_state_dict(state["mapper"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        best_val_loss = state.get("best_val_loss")
        print(f"[resume] Tiếp tục từ bước {step} ({resume_path})")

    # 4. một bước forward
    def forward_pass(w):
        batch_size, layers, w_dim = w.shape
        M = args.num_hypotheses

        # Ảnh gốc x = G(w), lớp hiện tại theo classifier, lớp đích ngẫu nhiên khác lớp hiện tại.
        with torch.no_grad():
            x_rec = U.decode(decoder, w)                                   # (B, 3, 256, 256)
            logits_x, phi_x = scorer(x_rec)                                # (B, C), (B, D)
            current_class = logits_x.argmax(dim=1)                         # (B,)
            offset = torch.randint(1, num_classes, (batch_size,), device=w.device)
            target_class = (current_class + offset) % num_classes          # (B,) luôn khác lớp hiện tại

        delta = mapper(w, target_class)                                    # (B, M, L, 512)
        w_hat = apply_delta(w, delta, scale=args.delta_scale)              # (B, M, L, 512)
        w_hat_flat = w_hat.reshape(batch_size * M, layers, w_dim)          # (B*M, L, 512)

        x_hat = U.decode(decoder, w_hat_flat)                              # (B*M, 3, 256, 256)
        logits_hat, phi_hat = scorer(x_hat)                                # (B*M, C), (B*M, D)

        loss, logs = compute_counterfactual_losses(
            logits_hat=logits_hat, phi_hat=phi_hat, phi_x=phi_x,
            target_class=target_class, num_hypotheses=M, d_star=args.d_star,
            lambda_target=args.lambda_target, lambda_sim=args.lambda_sim, lambda_div=args.lambda_div,
            div_margin=args.div_margin, target_min_confidence=args.target_min_confidence,
        )
        return loss, logs, x_rec, x_hat

    def save_samples(x_rec, x_hat, path, n_show=4):
        """Mỗi hàng: ảnh gốc, rồi M ảnh phản thực."""
        M = args.num_hypotheses
        n = min(n_show, x_rec.shape[0])
        x_hat = x_hat.detach().view(x_rec.shape[0], M, *x_hat.shape[1:])
        rows = []
        for i in range(n):
            rows.append(x_rec[i:i + 1].detach())
            rows.append(x_hat[i])
        grid = torch.cat(rows, dim=0).cpu()
        grid = ((grid + 1.0) / 2.0).clamp(0.0, 1.0)
        torchvision.utils.save_image(grid, path, nrow=1 + M, padding=2)

    # 5. validate 
    @torch.no_grad()
    def validate(save_path=None):
        mapper.eval()
        meter = RunningMean()
        fork_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(args.seed)  # cùng nhiễu và cùng lớp đích mỗi lần validate
            for batch_index, (w,) in enumerate(test_loader):
                if batch_index >= args.val_batches:
                    break
                loss, logs, x_rec, x_hat = forward_pass(w.to(device))
                meter.update(logs)
                if batch_index == 0 and save_path:
                    save_samples(x_rec, x_hat, save_path)
        mapper.train()
        return meter.mean()

    # 6. checkpoint
    def save_checkpoint(file_name):
        path = os.path.join(checkpoint_dir, file_name)
        torch.save({
            "step": step,
            "mapper": mapper.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "class_names": class_names,
            "opts": vars(args),
        }, path)
        uploader.upload_file(path, f"{args.name}/checkpoints/{file_name}")
        return path

    # 7. vòng huấn luyện
    mapper.train()
    train_meter = RunningMean()
    log_path = os.path.join(exp_dir, "log.jsonl")
    data_iterator = iter(train_loader)
    start_time = time.time()
    print(f"Bắt đầu train: bước {step} -> {args.max_steps}, d*={args.d_star}")

    while step < args.max_steps:
        try:
            (w,) = next(data_iterator)
        except StopIteration:
            data_iterator = iter(train_loader)
            (w,) = next(data_iterator)
        w = w.to(device)

        loss, logs, x_rec, x_hat = forward_pass(w)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(mapper.parameters(), args.grad_clip)
        optimizer.step()
        step += 1
        train_meter.update(logs)

        if step % args.log_interval == 0 or step == 1:
            averaged = train_meter.mean()
            print(f"[train] bước {step}/{args.max_steps} ({time.time() - start_time:.0f}s)  {format_logs(averaged)}")
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "split": "train", **averaged}) + "\n")
            train_meter.reset()

        if step % args.image_interval == 0 or step == 1:
            save_samples(x_rec, x_hat, os.path.join(image_dir, f"train_{step:06d}.jpg"))

        if step % args.val_interval == 0 or step == args.max_steps:
            val_logs = validate(os.path.join(image_dir, f"val_{step:06d}.jpg"))
            print(f"[val]   bước {step}  {format_logs(val_logs)}")
            with open(log_path, "a") as f:
                f.write(json.dumps({"step": step, "split": "val", **val_logs}) + "\n")
            if best_val_loss is None or val_logs["loss"] < best_val_loss:
                best_val_loss = val_logs["loss"]
                save_checkpoint("best_model.pt")
                print(f"[val]   best_model.pt được cập nhật (val loss {best_val_loss:.4f})")

        if step % args.save_interval == 0 or step == args.max_steps:
            save_checkpoint(f"iteration_{step}.pt")
            save_checkpoint("latest.pt")

    save_checkpoint("latest.pt")
    # Đẩy thêm log, ảnh mẫu, opt.json (checkpoint đã được đẩy riêng, bỏ qua cache latent vì nặng)
    uploader.upload_folder(exp_dir, args.name, ignore_patterns=["latents/*", "checkpoints/*"])
    print("Huấn luyện xong.")


def main():
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()