"""
Chọn d* cho L_sim, dựa theo notebook "stylegan2_W_statistics".

Notebook gốc: lấy N vector w từ không gian W (mapping network của StyleGAN2), tính
    ||w||, ||w - w_mean||, ||w_i - w_j||  rồi gợi ý d = mean, mean - 1*std, mean - 2*std.

Điểm cần lưu ý: trong L_sim, d* là bán kính trong không gian ĐẶC TRƯNG phi
(||phi(G(w_i)) - phi(x)||), không phải trong không gian W. Vì vậy script này làm cả hai:
    1. Thống kê trong W (đúng như notebook, để đối chiếu).
    2. Thống kê trong phi: sinh ảnh từ các w đó, trích phi, rồi tính cùng các đại lượng
       cộng thêm khoảng cách tới ảnh gần nhất. Đây mới là phần dùng để chọn --d_star.

Phải dùng CÙNG --feature_extractor với lúc train, vì thang đo của phi phụ thuộc vào mạng.

Ví dụ:
    python estimate_d.py --restyle_dir /kaggle/working/restyle-encoder --n_samples 3000
"""

import argparse
import json
import os


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)

    parser.add_argument("--restyle_dir", type=str, required=True, help="Thư mục repo restyle-encoder đã clone.")
    parser.add_argument("--restyle_ckpt", type=str, default=None, help="Checkpoint ReStyle cục bộ.")
    parser.add_argument("--restyle_hf_repo", type=str, default="dacntt-kltn/restyle-e4e-skin-lesion-ham10000")
    parser.add_argument("--restyle_hf_file", type=str, default=None)
    parser.add_argument("--no_patch_ops", action="store_true")

    parser.add_argument("--classifier_ckpt", type=str, default=None)
    parser.add_argument("--classifier_hf_repo", type=str, default="dacntt-kltn/mobilenetv4-ham10000")
    parser.add_argument("--classifier_hf_file", type=str,
                        default="checkpoints/mobilenetv4_small_skin_lesion_finetune_2/best.pth")
    parser.add_argument("--classifier_name", type=str, default="mobilenetv4_conv_small")
    parser.add_argument("--feature_extractor", type=str, default="classifier",
                        help="Phải trùng với train.py: 'classifier' hoặc 'timm:<tên model>'.")
    parser.add_argument("--image_size", type=int, default=256)

    parser.add_argument("--source", type=str, default="prior", choices=["prior", "latents"],
                        help="prior: lấy mẫu z -> w bằng mapping network của StyleGAN2 (như notebook). "
                             "latents: dùng W+ của ảnh thật đã đảo (cần --latents_path).")
    parser.add_argument("--latents_path", type=str, default=None,
                        help="File train_latents.pt do train.py tạo (dùng khi --source latents).")
    parser.add_argument("--n_samples", type=int, default=3000,
                        help="Số mẫu. Ma trận khoảng cách N x N nên đừng đặt quá lớn (vài nghìn là đủ).")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size khi sinh ảnh.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--hf_token", type=str, default=None)

    parser.add_argument("--out_json", type=str, default="d_stats.json", help="File JSON lưu thống kê và gợi ý.")
    parser.add_argument("--hist_path", type=str, default="d_stats_hist.png", help="Ảnh biểu đồ phân phối.")
    return parser


def summarize(tensor):
    """Thống kê một vector 1 chiều: mean, std, min, các phân vị, median, max."""
    import torch
    values = torch.sort(tensor.flatten().float()).values
    n = len(values)

    def percentile(q):
        return values[int(q * (n - 1))].item()

    return {
        "mean": values.mean().item(),
        "std": values.std().item(),
        "min": values[0].item(),
        "p05": percentile(0.05),
        "p10": percentile(0.10),
        "p25": percentile(0.25),
        "median": percentile(0.50),
        "max": values[-1].item(),
    }


def distance_statistics(vectors):
    """
    vectors: (N, D) trên CPU.
    Trả về dict các vector khoảng cách (giữ lại để vẽ biểu đồ):
        norm        ||v||
        to_mean     ||v - v_mean||
        pair        ||v_i - v_j|| với mọi cặp i < j
        nearest     khoảng cách từ mỗi v_i tới điểm gần nhất khác nó
    """
    import torch

    n = vectors.shape[0]
    mean_vector = vectors.mean(dim=0)

    distance_matrix = torch.cdist(vectors, vectors)                    # (N, N)
    upper = torch.triu_indices(n, n, offset=1)
    pair = distance_matrix[upper[0], upper[1]]

    nearest = distance_matrix.clone()
    nearest.fill_diagonal_(float("inf"))
    nearest = nearest.min(dim=1).values

    return {
        "norm": vectors.norm(dim=1),
        "to_mean": (vectors - mean_vector).norm(dim=1),
        "pair": pair,
        "nearest": nearest,
    }


def make_suggestions(pair_stats, nearest_stats):
    """Các giá trị d ứng viên. Ba giá trị đầu đúng như notebook (mean, mean-1std, mean-2std)."""
    mean, std = pair_stats["mean"], pair_stats["std"]
    return {
        "mean": mean,
        "mean_minus_1std": max(mean - std, 0.0),
        "mean_minus_2std": max(mean - 2 * std, 0.0),
        "pair_p10": pair_stats["p10"],
        "pair_p05": pair_stats["p05"],
        "nearest_median": nearest_stats["median"],
    }


def print_table(title, stats_by_name):
    print(f"\n{title}")
    header = f"{'':<14}{'mean':>10}{'std':>10}{'min':>10}{'p05':>10}{'p10':>10}{'p25':>10}{'median':>10}{'max':>10}"
    print(header)
    for name, s in stats_by_name.items():
        print(f"{name:<14}{s['mean']:>10.4f}{s['std']:>10.4f}{s['min']:>10.4f}{s['p05']:>10.4f}"
              f"{s['p10']:>10.4f}{s['p25']:>10.4f}{s['median']:>10.4f}{s['max']:>10.4f}")


def run(args):
    import torch

    import mapper_utils as U

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    U.set_seed(args.seed)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    restyle_ckpt = U.resolve_checkpoint(
        args.restyle_ckpt, args.restyle_hf_repo, args.restyle_hf_file,
        suffix="best_model.pt", token=hf_token, what="ReStyle-e4e",
    )
    classifier_ckpt = U.resolve_checkpoint(
        args.classifier_ckpt, args.classifier_hf_repo, args.classifier_hf_file,
        suffix="best.pth", token=hf_token, what="classifier",
    )
    net, _ = U.load_restyle(args.restyle_dir, restyle_ckpt, device, patch_ops=not args.no_patch_ops)
    decoder = net.decoder
    scorer, class_names = U.build_scorer(
        classifier_ckpt, args.classifier_name, args.feature_extractor, args.image_size, device
    )

    # ---------------- 1. lấy N latent ----------------
    n = args.n_samples
    with torch.no_grad():
        if args.source == "prior":
            # Giống notebook: z ~ N(0, I) -> w = mapping(z), không truncation (psi = 1).
            w_list = []
            for start in range(0, n, args.batch_size):
                batch = min(args.batch_size, n - start)
                z = torch.randn(batch, 512, device=device)
                w_list.append(decoder.style(z))                       # (batch, 512)
            w_for_images = torch.cat(w_list, dim=0)                   # (N, 512), decoder tự lặp lên 14 lớp
            w_vectors = w_for_images.cpu()                            # vector W để thống kê như notebook
            w_space_name = "W (512 chiều)"
        else:
            if not args.latents_path:
                raise ValueError("--source latents cần --latents_path")
            cache = torch.load(args.latents_path, map_location="cpu", weights_only=False)
            all_w = cache["w"]
            chosen = torch.randperm(len(all_w))[:n]
            w_for_images = all_w[chosen].to(device)                   # (N, 14, 512)
            n = len(w_for_images)
            w_vectors = w_for_images.flatten(1).cpu()                 # W+ trải phẳng (N, 14*512)
            w_space_name = "W+ trải phẳng (14*512 chiều)"

        # ---------------- 2. sinh ảnh, trích phi ----------------
        phi_list, predicted_classes = [], []
        for start in range(0, n, args.batch_size):
            batch_w = w_for_images[start:start + args.batch_size].to(device)
            images = U.decode(decoder, batch_w)
            logits, phi = scorer(images)
            phi_list.append(phi.float().cpu())
            predicted_classes.append(logits.argmax(dim=1).cpu())
        phi_vectors = torch.cat(phi_list, dim=0)                      # (N, D)
        predicted_classes = torch.cat(predicted_classes)

    print(f"\nĐã lấy {n} mẫu. Phân bố lớp theo classifier trên ảnh sinh ra:")
    for index, name in enumerate(class_names):
        count = int((predicted_classes == index).sum())
        print(f"  {name:<8}: {count} ({100.0 * count / n:.1f}%)")

    # ---------------- 3. thống kê ----------------
    w_distances = distance_statistics(w_vectors)
    phi_distances = distance_statistics(phi_vectors)

    w_summary = {name: summarize(values) for name, values in w_distances.items()}
    phi_summary = {name: summarize(values) for name, values in phi_distances.items()}

    print_table(f"[1] Không gian {w_space_name} (đối chiếu notebook, KHÔNG dùng cho d*)", {
        "||w||": w_summary["norm"], "||w-mean||": w_summary["to_mean"],
        "||wi-wj||": w_summary["pair"], "nearest": w_summary["nearest"],
    })
    print_table(f"[2] Không gian phi ({args.feature_extractor}, {phi_vectors.shape[1]} chiều), "
                f"dùng để chọn d*", {
        "||phi||": phi_summary["norm"], "||phi-mean||": phi_summary["to_mean"],
        "||phii-phij||": phi_summary["pair"], "nearest": phi_summary["nearest"],
    })

    w_suggestions = make_suggestions(w_summary["pair"], w_summary["nearest"])
    phi_suggestions = make_suggestions(phi_summary["pair"], phi_summary["nearest"])

    print("\nGợi ý d* theo kiểu notebook, tính trên ||phi_i - phi_j|| (không gian phi):")
    for key in ("mean", "mean_minus_1std", "mean_minus_2std"):
        print(f"  d* = {key:<16} = {phi_suggestions[key]:.4f}")
    print("Các mốc tham khảo thêm:")
    for key in ("pair_p10", "pair_p05", "nearest_median"):
        print(f"  d* = {key:<16} = {phi_suggestions[key]:.4f}")

    pair_mean = phi_summary["pair"]["mean"]
    print(f"\nGợi ý cho --div_margin (bình phương khoảng cách giữa các giả thuyết): "
          f"thử khoảng {(0.25 * pair_mean) ** 2:.4f} đến {pair_mean ** 2:.4f}")

    print("""
Cách đọc:
  - Khoảng cách trung bình giữa hai ảnh bất kỳ (mean) là cỡ "khác hẳn ảnh khác". Đặt d* gần mức đó
    thì L_sim gần như không giữ ảnh phản thực giống ảnh gốc. d* nên nhỏ hơn đáng kể.
  - mean_minus_2std, pair_p05 và nearest_median là các mốc thấp để bắt đầu. Các mốc này chỉ là
    heuristic. Hãy train thử 2-3 giá trị và chọn theo flip_rate (tỷ lệ lật nhãn) và ảnh mẫu trong
    thư mục images/.
  - d* quá nhỏ: ảnh gần như không đổi nên khó lật nhãn. d* quá lớn: ảnh có thể đổi sang người khác.""")

    # ---------------- 4. lưu JSON và biểu đồ ----------------
    result = {
        "feature_extractor": args.feature_extractor,
        "source": args.source,
        "n_samples": n,
        "class_names": class_names,
        "w": {"space": w_space_name, "summary": w_summary, "suggestions": w_suggestions},
        "phi": {"dim": int(phi_vectors.shape[1]), "summary": phi_summary, "suggestions": phi_suggestions},
    }
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nĐã lưu thống kê: {args.out_json}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(2, 3, figsize=(14, 6))
        rows = [("W", w_distances, w_suggestions), ("phi", phi_distances, phi_suggestions)]
        titles = [("norm", "||v||"), ("to_mean", "||v - v_mean||"), ("pair", "||v_i - v_j||")]
        for row, (space, distances, suggestions) in enumerate(rows):
            for column, (key, title) in enumerate(titles):
                axis = axes[row, column]
                axis.hist(distances[key].numpy(), bins=50)
                axis.axvline(distances[key].mean().item(), color="r", linestyle="--", label="mean")
                if key == "pair":
                    axis.axvline(suggestions["mean_minus_2std"], color="g", linestyle=":", label="mean-2std")
                axis.set_title(f"{space}: {title}")
                axis.legend()
        plt.tight_layout()
        plt.savefig(args.hist_path, dpi=120)
        print(f"Đã lưu biểu đồ: {args.hist_path}")
    except Exception as error:
        print(f"Bỏ qua biểu đồ ({error})")


def main():
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()