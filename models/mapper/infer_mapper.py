"""
Kiểm thử mapper trên ảnh bất kỳ.

Với mỗi ảnh đầu vào script sẽ:
    1. In dự đoán của classifier trên ảnh gốc (và trên ảnh tái tạo G(E(x)) để so sánh).
    2. Đảo ảnh sang W+ bằng ReStyle-e4e, chạy mapper để sinh M ảnh phản thực cho từng lớp đích.
    3. In dự đoán của classifier trên từng ảnh phản thực.
    4. Vẽ hình: mỗi hàng là một lớp đích, cột đầu là ảnh gốc, các cột sau là M ảnh phản thực,
       tiêu đề ghi dự đoán của classifier. Hình được lưu vào --out_dir.
    5. Vẽ heatmap |ảnh phản thực - ảnh gốc| với cùng bố cục, lưu vào --out_dir.

Ví dụ:
    python infer_mapper.py --restyle_dir /kaggle/working/restyle-encoder \\
        --images /path/a.jpg /path/b.jpg --mapper_hf_file mapper-training-runs/mapper_v1/checkpoints/latest.pt
"""

import json
import os

from mapper_args import build_infer_parser


def parse_target(target_arg, class_names):
    """Đổi --target_class (tên hoặc chỉ số) thành chỉ số lớp."""
    if target_arg in class_names:
        return class_names.index(target_arg)
    try:
        index = int(target_arg)
    except ValueError:
        raise ValueError(f"--target_class '{target_arg}' không có trong {class_names}")
    if not 0 <= index < len(class_names):
        raise ValueError(f"Chỉ số lớp {index} nằm ngoài [0, {len(class_names) - 1}]")
    return index


def probabilities_text(probs, class_names):
    """Ví dụ: 'bkl 0.05 | mel 0.07 | nv 0.88'."""
    return " | ".join(f"{name} {float(p):.2f}" for name, p in zip(class_names, probs))


def to_display(image_tensor):
    """(3, H, W) trong [-1, 1] -> (H, W, 3) numpy trong [0, 1]."""
    return ((image_tensor.detach().cpu().permute(1, 2, 0) + 1.0) / 2.0).clamp(0.0, 1.0).numpy()


def run(args):
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    import mapper_utils as U
    from mapper import apply_delta

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    U.set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    # ---------------- nạp E, G, classifier, mapper ----------------
    restyle_ckpt = U.resolve_checkpoint(
        args.restyle_ckpt, args.restyle_hf_repo, args.restyle_hf_file,
        suffix="best_model.pt", token=hf_token, what="ReStyle-e4e",
    )
    classifier_ckpt = U.resolve_checkpoint(
        args.classifier_ckpt, args.classifier_hf_repo, args.classifier_hf_file,
        suffix="best.pth", token=hf_token, what="classifier",
    )
    mapper_ckpt = U.resolve_checkpoint(
        args.mapper_ckpt, args.mapper_hf_repo, args.mapper_hf_file,
        suffix="latest.pt", token=hf_token, what="mapper",
    )

    net, restyle_opts = U.load_restyle(args.restyle_dir, restyle_ckpt, device, patch_ops=not args.no_patch_ops)
    decoder = net.decoder
    scorer, class_names = U.build_scorer(
        classifier_ckpt, args.classifier_name, args.feature_extractor, args.image_size, device
    )
    num_layers = getattr(decoder, "n_latent", 14)
    mapper, mapper_class_names, delta_scale, _ = U.load_mapper(
        mapper_ckpt, device, num_layers, args.num_hypotheses, args.delta_scale
    )
    if list(mapper_class_names) != list(class_names):
        raise ValueError(f"Thứ tự lớp của mapper {mapper_class_names} khác của classifier {class_names}")
    num_classes = len(class_names)
    num_hypotheses = mapper.num_hypotheses

    n_iters = int(getattr(restyle_opts, "n_iters_per_batch", 5))
    avg_image = U.get_average_image(net, device)

    fixed_target = parse_target(args.target_class, class_names) if args.target_class is not None else None

    all_results = []

    for image_path in args.images:
        stem = os.path.splitext(os.path.basename(image_path))[0]

        # ---------------- ảnh gốc: dự đoán của classifier ----------------
        x = U.ImagePathDataset([image_path])[0].unsqueeze(0).to(device)       # (1, 3, 256, 256) trong [-1, 1]
        with torch.no_grad():
            logits_x, _ = scorer(x)
            probs_x = torch.softmax(logits_x, dim=-1)[0].cpu()
            predicted = int(probs_x.argmax())

            # Đảo sang W+ và tái tạo (để biết encoder làm sai lệch bao nhiêu)
            w = U.invert_batch(net, x, avg_image, n_iters)                    # (1, 14, 512)
            x_rec = U.decode(decoder, w)
            logits_rec, _ = scorer(x_rec)
            probs_rec = torch.softmax(logits_rec, dim=-1)[0].cpu()

        print("=" * 78)
        print(f"Ảnh: {image_path}")
        print(f"  Dự đoán trên ẢNH GỐC     : {class_names[predicted]:<4} ({probs_x[predicted]:.3f})   "
              f"[{probabilities_text(probs_x, class_names)}]")
        print(f"  Dự đoán trên ảnh tái tạo : {class_names[int(probs_rec.argmax())]:<4} "
              f"({probs_rec.max():.3f})   [{probabilities_text(probs_rec, class_names)}]")

        # ---------------- các lớp đích ----------------
        if fixed_target is not None:
            if fixed_target == predicted:
                print(f"  Cảnh báo: lớp đích '{class_names[fixed_target]}' trùng lớp dự đoán trên ảnh gốc.")
            targets = [fixed_target]
        else:
            targets = [c for c in range(num_classes) if c != predicted]

        rows = []
        with torch.no_grad():
            for target in targets:
                target_tensor = torch.tensor([target], device=device)
                delta = mapper(w, target_tensor)                              # (1, M, L, 512)
                w_hat = apply_delta(w, delta, scale=delta_scale)              # (1, M, L, 512)
                x_hat = U.decode(decoder, w_hat.reshape(num_hypotheses, num_layers, w.shape[2]))
                logits_hat, _ = scorer(x_hat)
                probs_hat = torch.softmax(logits_hat, dim=-1).cpu()           # (M, C)

                print(f"  Lớp đích: {class_names[target]}")
                for m in range(num_hypotheses):
                    p = probs_hat[m]
                    reached = "đạt lớp đích" if int(p.argmax()) == target else "chưa đạt"
                    print(f"    phản thực {m + 1}: dự đoán {class_names[int(p.argmax())]:<4} "
                          f"({p.max():.3f}) | p[{class_names[target]}]={p[target]:.3f} | {reached}   "
                          f"[{probabilities_text(p, class_names)}]")

                rows.append({
                    "target": target,
                    "images": x_hat.detach().cpu(),
                    "probs": probs_hat,
                })

        # ---------------- vẽ hình ----------------
        n_rows, n_cols = len(rows), 1 + num_hypotheses
        figure, axes = plt.subplots(n_rows, n_cols, figsize=(3.8 * n_cols, 4.9 * n_rows), squeeze=False)
        for r, row in enumerate(rows):
            target = row["target"]
            axes[r][0].imshow(to_display(x[0]))
            axes[r][0].set_title(
                f"Ảnh gốc\nDự đoán: {class_names[predicted]} ({probs_x[predicted]:.2f})\n"
                f"Lớp đích của hàng: {class_names[target]}",
                fontsize=9,
                pad=8,
            )
            for m in range(num_hypotheses):
                p = row["probs"][m]
                reached = int(p.argmax()) == target
                axes[r][m + 1].imshow(to_display(row["images"][m]))
                axes[r][m + 1].set_title(
                    f"Phản thực {m + 1}\nDự đoán: {class_names[int(p.argmax())]} ({p.max():.2f})\n"
                    f"p[{class_names[target]}]={p[target]:.2f}",
                    fontsize=9,
                    pad=8,
                    color="green" if reached else "red",
                )
        for axis in axes.flatten():
            axis.axis("off")
        figure.suptitle(f"{stem}  (xanh: classifier dự đoán đúng lớp đích, đỏ: chưa)", fontsize=11)
        # h_pad lớn để tiêu đề 3 dòng của hàng dưới không chạm vào ảnh của hàng trên;
        # rect chừa chỗ phía trên cho suptitle.
        figure.tight_layout(rect=[0, 0, 1, 0.97], h_pad=3.0, w_pad=1.5)

        figure_path = os.path.join(args.out_dir, f"{stem}_counterfactuals.png")
        figure.savefig(figure_path, dpi=130, bbox_inches="tight")
        print(f"  Đã lưu hình: {figure_path}")
        if args.show:
            plt.show()
        plt.close(figure)

        # ---------------- heatmap: |ảnh phản thực - ảnh gốc| ----------------
        # "original": so với ảnh gốc x.
        # "reconstruction": so với ảnh tái tạo G(E(x)); cách này loại phần sai lệch do encoder,
        # chỉ còn phần thay đổi do mapper gây ra.
        baseline_name = getattr(args, "heatmap_baseline", "original")
        baseline = x[0] if baseline_name == "original" else x_rec[0]
        base_np = to_display(baseline)

        diffs = []  # diffs[r][m] = (H, W)
        for row in rows:
            diffs.append([
                abs(to_display(row["images"][m]) - base_np).mean(axis=2)
                for m in range(num_hypotheses)
            ])
        vmax = max(float(d.max()) for per_row in diffs for d in per_row) + 1e-8  # thang màu dùng chung

        # Mỗi lớp đích gồm 3 hàng: (1) ảnh phản thực, (2) heatmap, (3) heatmap phủ lên ảnh gốc.
        n_sub = 3
        heat_fig, heat_axes = plt.subplots(
            n_rows * n_sub, n_cols, figsize=(3.8 * n_cols, 4.0 * n_rows * n_sub), squeeze=False
        )
        im = None
        orig_np = to_display(x[0])
        for r, row in enumerate(rows):
            target = row["target"]
            r0 = r * n_sub
            for k in range(n_sub):
                heat_axes[r0 + k][0].imshow(orig_np)
            heat_axes[r0][0].set_title(
                f"Ảnh gốc\nDự đoán: {class_names[predicted]} ({probs_x[predicted]:.2f})\n"
                f"Lớp đích của hàng: {class_names[target]}",
                fontsize=9,
                pad=8,
            )
            heat_axes[r0 + 1][0].set_title("Ảnh gốc", fontsize=9, pad=8)
            heat_axes[r0 + 2][0].set_title("Ảnh gốc", fontsize=9, pad=8)
            for m in range(num_hypotheses):
                d = diffs[r][m]
                p = row["probs"][m]

                # Hàng 1: ảnh phản thực
                reached = int(p.argmax()) == target
                heat_axes[r0][m + 1].imshow(to_display(row["images"][m]))
                heat_axes[r0][m + 1].set_title(
                    f"Phản thực {m + 1}\nDự đoán: {class_names[int(p.argmax())]} ({p.max():.2f})\n"
                    f"p[{class_names[target]}]={p[target]:.2f}",
                    fontsize=9,
                    pad=8,
                    color="green" if reached else "red",
                )
                # Hàng 2: heatmap độ khác biệt
                im = heat_axes[r0 + 1][m + 1].imshow(d, cmap="inferno", vmin=0, vmax=vmax)
                heat_axes[r0 + 1][m + 1].set_title(
                    f"Heatmap {m + 1}\nmean={d.mean():.3f} | max={d.max():.3f}", fontsize=9, pad=8
                )
                # Hàng 3: heatmap phủ lên ảnh gốc
                heat_axes[r0 + 2][m + 1].imshow(orig_np)
                heat_axes[r0 + 2][m + 1].imshow(d, cmap="inferno", vmin=0, vmax=vmax, alpha=0.55)
                heat_axes[r0 + 2][m + 1].set_title(f"Heatmap {m + 1} phủ lên ảnh gốc", fontsize=9, pad=8)
        for axis in heat_axes.flatten():
            axis.axis("off")
        heat_fig.suptitle(
            f"{stem}  (xanh: classifier dự đoán đúng lớp đích, đỏ: chưa)\n"
            f"Heatmap: |phản thực − {'ảnh gốc' if baseline_name == 'original' else 'ảnh tái tạo'}| "
            f"(sáng = thay đổi nhiều, thang màu dùng chung)", fontsize=11,
        )
        heat_fig.tight_layout(rect=[0, 0, 0.93, 0.97], h_pad=3.0, w_pad=1.5)
        cbar_ax = heat_fig.add_axes([0.94, 0.15, 0.015, 0.7])
        heat_fig.colorbar(im, cax=cbar_ax)

        heatmap_path = os.path.join(args.out_dir, f"{stem}_heatmaps.png")
        heat_fig.savefig(heatmap_path, dpi=130, bbox_inches="tight")
        print(f"  Đã lưu heatmap: {heatmap_path}")
        if args.show:
            plt.show()
        plt.close(heat_fig)

        all_results.append({
            "image": image_path,
            "figure": figure_path,
            "heatmap_figure": heatmap_path,
            "original_probs": {class_names[c]: float(probs_x[c]) for c in range(num_classes)},
            "reconstruction_probs": {class_names[c]: float(probs_rec[c]) for c in range(num_classes)},
            "counterfactuals": [
                {
                    "target": class_names[row["target"]],
                    "hypotheses": [
                        {class_names[c]: float(row["probs"][m][c]) for c in range(num_classes)}
                        for m in range(num_hypotheses)
                    ],
                }
                for row in rows
            ],
        })

    json_path = os.path.join(args.out_dir, "infer_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print("=" * 78)
    print(f"Đã lưu kết quả: {json_path}")


def main():
    args = build_infer_parser(description=__doc__).parse_args()
    run(args)


if __name__ == "__main__":
    main()