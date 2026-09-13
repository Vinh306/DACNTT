import os, sys
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
import time
import torch

from options.train_options import TrainOptions
from dataset import create_dataloaders
from classifier import MobileNetV4Classifier
from utils.util import AverageMeter

if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def get_log_path(opt):
    """Đường dẫn file log: checkpoints_dir/name/train_log.txt"""
    return os.path.join(opt.checkpoints_dir, opt.name, 'train_log.txt')


def init_log_file(opt):
    log_path = get_log_path(opt)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    file_exists = os.path.isfile(log_path)
    if not (opt.continue_train and file_exists):
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write('epoch\ttrain_loss\ttrain_acc\tval_loss\tval_acc\tlr\ttime_sec\n')
    return log_path


def log_epoch(log_path, epoch, train_loss, train_acc, val_loss, val_acc, lr, elapsed):
    """Ghi thêm một dòng thông số của epoch vào file log."""
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(f'{epoch}\t{train_loss:.4f}\t{train_acc:.4f}\t'
                f'{val_loss:.4f}\t{val_acc:.4f}\t{lr:.7f}\t{elapsed:.1f}\n')


def validate(model, loader):
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for images, labels in loader:
        loss, acc, _, _ = model.eval_step(images, labels)
        loss_meter.update(loss, images.size(0))
        acc_meter.update(acc, images.size(0))
    return loss_meter.avg, acc_meter.avg


def main():
    opt = TrainOptions().parse()
    torch.manual_seed(opt.seed)

    loaders, class_to_idx = create_dataloaders(opt)
    print(f'classes: {class_to_idx}')
    print(f'train samples: {len(loaders["train"].dataset)} | '
          f'val samples: {len(loaders["val"].dataset)}')

    model = MobileNetV4Classifier(opt)

    start_epoch = opt.epoch_count
    if opt.continue_train:
        loaded_class_to_idx, loaded_epoch = model.load_networks(opt.epoch)
        class_to_idx = loaded_class_to_idx or class_to_idx
        print(f'resumed from checkpoint "{opt.epoch}" (epoch đã lưu: {loaded_epoch})')

    total_epochs = opt.n_epochs + opt.n_epochs_decay
    log_path = init_log_file(opt)
    print(f'ghi log training vào: {log_path}')

    for epoch in range(start_epoch, total_epochs + 1):
        epoch_start = time.time()

        if opt.freeze_backbone_epochs > 0:
            model.set_backbone_freeze(epoch <= opt.freeze_backbone_epochs)

        train_loss, train_acc = AverageMeter(), AverageMeter()
        for i, (images, labels) in enumerate(loaders['train']):
            loss, acc = model.train_step(images, labels)
            train_loss.update(loss, images.size(0))
            train_acc.update(acc, images.size(0))

            if (i + 1) % opt.print_freq == 0:
                print(f'[epoch {epoch}/{total_epochs}] iter {i + 1}/{len(loaders["train"])} '
                      f'loss={train_loss.avg:.4f} acc={train_acc.avg:.4f}')

        val_loss, val_acc = validate(model, loaders['val'])
        model.update_learning_rate(metric=val_acc)

        elapsed = time.time() - epoch_start
        print(f'== epoch {epoch} xong sau {elapsed:.1f}s | '
              f'train_loss={train_loss.avg:.4f} train_acc={train_acc.avg:.4f} | '
              f'val_loss={val_loss:.4f} val_acc={val_acc:.4f} ==')

        current_lr = model.optimizer.param_groups[0]['lr']
        log_epoch(log_path, epoch, train_loss.avg, train_acc.avg,
                  val_loss, val_acc, current_lr, elapsed)

        if val_acc > model.best_val_acc:
            model.best_val_acc = val_acc
            model.save_best(epoch=epoch, class_to_idx=class_to_idx)
            print(f'  -> lưu best model mới (val_acc={val_acc:.4f})')

        if epoch % opt.save_epoch_freq == 0:
            model.save_networks(epoch, class_to_idx)
        if epoch % opt.save_latest_freq == 0:
            model.save_networks('latest', class_to_idx)

    print(f'training hoàn tất. best val acc = {model.best_val_acc:.4f}')


if __name__ == '__main__':
    main()