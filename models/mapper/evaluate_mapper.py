"""
Đánh giá mapper trên một tập ảnh gốc bằng ba chỉ số:
    - Counterfactual Validity (CV, tau = 0.8)
    - Rarity Score (RS, k láng giềng gần nhất trong không gian đặc trưng phi)
    - FID (Inception-v3, giữa ảnh phản thực và ảnh thật)

Cách làm:
    - Mỗi ảnh gốc trong --eval_split được tạo phản thực cho MỌI lớp khác lớp mà classifier dự đoán
      trên ảnh gốc, mỗi lớp đích M giả thuyết. Tổng số ảnh phản thực = N x (C - 1) x M.
    - Tập tham chiếu ảnh THẬT cho RS và FID là --ref_split (mặc định train), tách khỏi tập tạo
      phản thực (mặc định test) để ảnh gốc không tự trở thành láng giềng gần nhất của phản thực.
    - Ngoài ba chỉ số chính, script còn tính "mốc thực": chính các chỉ số RS và FID nhưng cho ảnh
      thật của --eval_split so với --ref_split. Mốc này cho biết giá trị nào là bình thường khi
      ảnh thật cũng bị đem ra so, vì thang đo của RS và FID phụ thuộc mạng đặc trưng và số mẫu.

Ví dụ:
    python evaluate_mapper.py --restyle_dir /kaggle/working/restyle-encoder \\
        --data_dir /kaggle/working/datasets/ham10000_skin
"""

import json
import os

from mapper_args import build_eval_parser


def to_01(images):
    """Ảnh trong [-1, 1] -> [0, 1]."""
    return ((images + 1.0) / 2.0).clamp(0.0, 1.0)


def run(args):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    import cf_metrics as CFM
    import mapper_utils as U
    from mapper import apply_delta

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    U.set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    if args.eval_split == args.ref_split:
        print("[cảnh báo] --eval_split trùng --ref_split: ảnh gốc sẽ là láng giềng của chính nó, "
              "RS và FID sẽ bị thiên lệch. Nên để hai tập khác nhau.")

    # ---------------- 1. nạp model ----------------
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
    M = mapper.num_hypotheses
    inception = CFM.InceptionFeatures(device)

    # ---------------- 2. latent W+ của ảnh gốc cần tạo phản thực ----------------
    latents_dir = args.latents_dir or os.path.join(args.out_dir, "latents")
    latents, eval_paths = U.get_or_extract_latents(
        net, restyle_opts,
        split_dir=os.path.join(args.data_dir, args.eval_split),
        cache_path=os.path.join(latents_dir, f"{args.eval_split}_latents.pt"),
        restyle_id=U.make_restyle_id(args),
        device=device, limit=args.max_images,
        batch_size=args.batch_size, num_workers=args.workers, recompute=args.recompute_latents,
    )
    num_images = len(eval_paths)

    ref_paths = U.list_images(os.path.join(args.data_dir, args.ref_split))
    if not ref_paths:
        raise FileNotFoundError(f"Không có ảnh nào trong {os.path.join(args.data_dir, args.ref_split)}")
    if args.ref_max_images:
        ref_paths = ref_paths[:args.ref_max_images]

    # ---------------- 3. đặc trưng của ảnh THẬT (tham chiếu và ảnh gốc) ----------------
    @torch.no_grad()
    def real_pass(paths, description):
        """Với ảnh thật: xác suất của classifier, đặc trưng phi và đặc trưng Inception."""
        loader = DataLoader(U.ImagePathDataset(paths), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)
        probs, phis, incs = [], [], []
        for batch in tqdm(loader, desc=description):
            batch = batch.to(device)
            logits, phi = scorer(batch)
            probs.append(torch.softmax(logits, dim=-1).cpu())
            phis.append(phi.float().cpu())
            incs.append(inception(to_01(batch)))
        return torch.cat(probs), torch.cat(phis), torch.cat(incs)

    probs_ref, phi_ref, inc_ref = real_pass(ref_paths, f"Ảnh thật tham chiếu ({args.ref_split})")
    probs_eval, phi_eval, inc_eval = real_pass(eval_paths, f"Ảnh gốc ({args.eval_split})")
    current_class = probs_eval.argmax(dim=1)                                  # (N,) lớp dự đoán trên ảnh gốc

    # ---------------- 4. sinh ảnh phản thực cho mọi lớp đích ----------------
    # Với offset o = 1..C-1: lớp đích = (lớp hiện tại + o) % C, tức đủ C-1 lớp khác lớp hiện tại.
    generated = {offset: {"probs": [], "phi": [], "inc": [], "target": []} for offset in range(1, num_classes)}

    with torch.no_grad():
        for start in tqdm(range(0, num_images, args.batch_size), desc="Sinh ảnh phản thực"):
            w = latents[start:start + args.batch_size].to(device)             # (b, L, 512)
            b = w.shape[0]
            current = current_class[start:start + b].to(device)

            for offset in range(1, num_classes):
                target = (current + offset) % num_classes                     # (b,)
                delta = mapper(w, target)                                     # (b, M, L, 512)
                w_hat = apply_delta(w, delta, scale=delta_scale)              # (b, M, L, 512)
                x_hat = U.decode(decoder, w_hat.reshape(b * M, num_layers, w.shape[2]))

                logits_hat, phi_hat = scorer(x_hat)
                store = generated[offset]
                store["probs"].append(torch.softmax(logits_hat, dim=-1).view(b, M, num_classes).cpu())
                store["phi"].append(phi_hat.float().view(b, M, -1).cpu())
                store["inc"].append(inception(to_01(x_hat)).view(b, M, -1))
                store["target"].append(target.cpu())

    # ---------------- 5. gộp thành mảng phẳng theo từng ảnh phản thực ----------------
    probs_source_all, probs_cf_all, phi_cf_all, inc_cf_all = [], [], [], []
    target_all, source_all = [], []

    for offset in range(1, num_classes):
        store = generated[offset]
        probs_cf = torch.cat(store["probs"])                                  # (N, M, C)
        target = torch.cat(store["target"])                                   # (N,)

        probs_source_all.append(probs_eval[:, None, :].expand(-1, M, -1).reshape(-1, num_classes))
        probs_cf_all.append(probs_cf.reshape(-1, num_classes))
        phi_cf_all.append(torch.cat(store["phi"]).reshape(-1, phi_eval.shape[1]))
        inc_cf_all.append(torch.cat(store["inc"]).reshape(-1, inc_eval.shape[1]))
        target_all.append(target[:, None].expand(-1, M).reshape(-1))
        source_all.append(current_class[:, None].expand(-1, M).reshape(-1))

    probs_source = torch.cat(probs_source_all)
    probs_cf = torch.cat(probs_cf_all)
    phi_cf = torch.cat(phi_cf_all)
    inc_cf = torch.cat(inc_cf_all)
    target_flat = torch.cat(target_all)
    source_flat = torch.cat(source_all)
    num_cf = probs_cf.shape[0]

    # ---------------- 6. Counterfactual Validity ----------------
    cv, valid = CFM.counterfactual_validity(probs_source, probs_cf, tau=args.cv_tau, norm=args.cv_norm)
    predicted_cf = probs_cf.argmax(dim=1)
    reached_target = (predicted_cf == target_flat).float().mean().item()
    decision_changed = (predicted_cf != source_flat).float().mean().item()

    # CV theo từng cặp (ảnh gốc, lớp đích): chỉ cần ít nhất 1 trong M giả thuyết hợp lệ
    valid_per_pair = valid.view(num_classes - 1, num_images, M)
    cv_any_hypothesis = valid_per_pair.any(dim=2).float().mean().item()

    per_target = {}
    for c, name in enumerate(class_names):
        mask = target_flat == c
        if mask.any():
            per_target[name] = {
                "count": int(mask.sum()),
                "cv": valid[mask].float().mean().item(),
                "reached_target": (predicted_cf[mask] == c).float().mean().item(),
            }

    # ---------------- 7. Rarity Score ----------------
    rarity_cf = CFM.rarity_scores(phi_cf, phi_ref, k=args.rarity_k)
    rarity_real = CFM.rarity_scores(phi_eval, phi_ref, k=args.rarity_k)

    # ---------------- 8. FID ----------------
    fid_cf = CFM.frechet_distance(inc_cf, inc_ref)
    fid_real = CFM.frechet_distance(inc_eval, inc_ref)

    # ---------------- 9. in kết quả ----------------
    print("\n" + "=" * 78)
    print(f"Ảnh gốc: {num_images} ({args.eval_split}) | tham chiếu thật: {len(ref_paths)} ({args.ref_split}) | "
          f"M={M} | phản thực: {num_cf}")
    print(f"Mapper: {os.path.basename(mapper_ckpt)} | delta_scale={delta_scale} | phi: {args.feature_extractor}")
    print("=" * 78)

    print(f"\n[1] Counterfactual Validity (tau={args.cv_tau}, chuẩn {args.cv_norm.upper()})")
    print(f"    CV (mọi phản thực)               : {cv:.4f}")
    print(f"    CV (>=1 trong {M} giả thuyết)       : {cv_any_hypothesis:.4f}   (tính theo cặp ảnh gốc - lớp đích)")
    print(f"    Tỷ lệ classifier xếp vào lớp đích: {reached_target:.4f}")
    print(f"    Tỷ lệ quyết định bị đổi          : {decision_changed:.4f}")
    for name, stats in per_target.items():
        print(f"      lớp đích {name:<4}: n={stats['count']:<6} CV={stats['cv']:.4f}  "
              f"đạt lớp đích={stats['reached_target']:.4f}")

    print(f"\n[2] Rarity Score (k={args.rarity_k}, phi = {args.feature_extractor}, tham chiếu {args.ref_split})")
    rs_stats, rs_real_stats = CFM.describe(rarity_cf), CFM.describe(rarity_real)
    print(f"    Ảnh phản thực: mean={rs_stats['mean']:.4f}  std={rs_stats['std']:.4f}  median={rs_stats['median']:.4f}")
    print(f"    Mốc ảnh thật : mean={rs_real_stats['mean']:.4f}  std={rs_real_stats['std']:.4f}  "
          f"median={rs_real_stats['median']:.4f}")

    print(f"\n[3] FID (Inception-v3 pool3, so với ảnh thật {args.ref_split})")
    print(f"    Ảnh phản thực : {fid_cf:.2f}   (n={num_cf})")
    print(f"    Mốc ảnh thật  : {fid_real:.2f}   (n={num_images}, {args.eval_split} so với {args.ref_split})")
    if num_cf < 2048 or num_images < 2048:
        print("    Lưu ý: số mẫu ít hơn 2048 (số chiều đặc trưng) nên FID bị lệch cao và không so được "
              "với con số trong bài báo khác. Chỉ nên so giữa các lần chạy cùng số mẫu.")

    # ---------------- 10. lưu JSON ----------------
    result = {
        "config": {
            "mapper_ckpt": mapper_ckpt, "eval_split": args.eval_split, "ref_split": args.ref_split,
            "num_images": num_images, "num_ref_images": len(ref_paths), "num_hypotheses": M,
            "num_counterfactuals": num_cf, "delta_scale": delta_scale,
            "feature_extractor": args.feature_extractor, "cv_tau": args.cv_tau, "cv_norm": args.cv_norm,
            "rarity_k": args.rarity_k, "seed": args.seed,
        },
        "counterfactual_validity": {
            "cv": cv, "cv_any_hypothesis": cv_any_hypothesis,
            "reached_target": reached_target, "decision_changed": decision_changed,
            "per_target_class": per_target,
        },
        "rarity_score": {"counterfactual": rs_stats, "real_baseline": rs_real_stats},
        "fid": {"counterfactual": fid_cf, "real_baseline": fid_real},
    }
    json_path = os.path.join(args.out_dir, args.out_json)
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nĐã lưu kết quả: {json_path}")


def main():
    args = build_eval_parser(description=__doc__).parse_args()
    run(args)


if __name__ == "__main__":
    main()