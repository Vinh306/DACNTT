import os, sys
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
import torch
from options.test_options import TestOptions
from classifier import MobileNetV4Classifier
from dataset import create_dataloaders
from utils.metrics import save_confusion_matrix, save_classification_report
from utils.util import mkdirs

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def main():
    opt = TestOptions().parse()
    # Tự động đồng bộ num_classes từ checkpoint đã lưu (tránh lỗi size mismatch)
    ckpt_dir = os.path.join(opt.checkpoints_dir, opt.name)
    for ckpt_name in [f'{opt.epoch}.pth', f'epoch_{opt.epoch}.pth', opt.epoch]:
        ckpt_path = os.path.join(ckpt_dir, ckpt_name)
        if os.path.isfile(ckpt_path):
            ckpt_meta = torch.load(ckpt_path, map_location='cpu')
            if ckpt_meta.get('class_to_idx'):
                opt.num_classes = len(ckpt_meta['class_to_idx'])
            elif ckpt_meta.get('opt', {}).get('num_classes'):
                opt.num_classes = ckpt_meta['opt']['num_classes']
            break
    loaders, class_to_idx = create_dataloaders(opt)
    loader = loaders.get(opt.split)
    if loader is None:
        raise ValueError(f'split "{opt.split}" không tồn tại trong {opt.dataroot}')
    model = MobileNetV4Classifier(opt)
    ckpt_class_to_idx, loaded_epoch = model.load_networks(opt.epoch)
    class_to_idx = ckpt_class_to_idx or class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    all_preds, all_labels = [], []
    for images, labels in loader:
        _, _, preds, _ = model.eval_step(images, labels)
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    out_dir = os.path.join(opt.results_dir, opt.name)
    mkdirs(out_dir)

    acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    print(f'checkpoint: {opt.epoch} (epoch đã lưu: {loaded_epoch})')
    print(f'{opt.split} accuracy: {acc:.4f}')

    save_classification_report(
        all_labels, all_preds, class_names,
        os.path.join(out_dir, f'{opt.split}_report.txt'))
    save_confusion_matrix(
        all_labels, all_preds, class_names,
        os.path.join(out_dir, f'{opt.split}_confusion_matrix.png'))

    print(f'kết quả đã lưu tại {out_dir}')


if __name__ == '__main__':
    main()
