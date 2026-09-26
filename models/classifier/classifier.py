import os
import torch
import torch.nn as nn
import timm


class MobileNetV4Classifier:
    """backbone MobileNetV4 và logic optimizer, learning-rate schedule, train/eval step và checkpoint save/load."""

    def __init__(self, opt):
        self.opt = opt
        self.device = torch.device(f'cuda:{opt.gpu_ids[0]}') if opt.gpu_ids else torch.device('cpu')
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)
        os.makedirs(self.save_dir, exist_ok=True)

        self.net = timm.create_model(
            opt.model_name,
            pretrained=opt.pretrained,
            num_classes=opt.num_classes,
            in_chans=opt.in_chans,
        ).to(self.device)

        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=getattr(opt, 'label_smoothing', 0.0))

        if opt.is_train:
            self.optimizer = self._build_optimizer()
            self.scheduler = self._build_scheduler()

        self.best_val_acc = 0.0

    # optimizer / scheduler 
    def _build_optimizer(self):
        opt = self.opt
        params = self.net.parameters()
        if opt.optimizer == 'adam':
            return torch.optim.Adam(params, lr=opt.lr, weight_decay=opt.weight_decay)
        if opt.optimizer == 'adamw':
            return torch.optim.AdamW(params, lr=opt.lr, weight_decay=opt.weight_decay)
        if opt.optimizer == 'sgd':
            return torch.optim.SGD(params, lr=opt.lr, momentum=opt.momentum,
                                    weight_decay=opt.weight_decay)
        raise NotImplementedError(opt.optimizer)

    def _build_scheduler(self):
        opt = self.opt

        def lambda_rule(epoch):
            # LambdaLR truyền epoch 0-indexed -> quy đổi về epoch thật
            current_epoch = epoch + opt.epoch_count
            if current_epoch <= opt.n_epochs:
                return 1.0
            decay_ratio = (current_epoch - opt.n_epochs) / float(opt.n_epochs_decay + 1)
            return max(0.0, 1.0 - decay_ratio)

        if opt.lr_policy == 'linear':
            return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda_rule)
        if opt.lr_policy == 'step':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=opt.lr_decay_iters, gamma=0.1)
        if opt.lr_policy == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=opt.n_epochs + opt.n_epochs_decay)
        if opt.lr_policy == 'plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='max', factor=0.5, patience=5)
        raise NotImplementedError(opt.lr_policy)

    def update_learning_rate(self, metric=None):
        if self.opt.lr_policy == 'plateau':
            self.scheduler.step(metric)
        else:
            self.scheduler.step()
        lr = self.optimizer.param_groups[0]['lr']
        print(f'learning rate = {lr:.7f}')

    def set_backbone_freeze(self, freeze: bool):
        """Đóng băng toàn bộ tham số trừ lớp classifier head cuối."""
        head_keywords = ('classifier', 'fc', 'head')
        for name, param in self.net.named_parameters():
            if not any(k in name for k in head_keywords):
                param.requires_grad = not freeze
        
        self._freeze_bn = freeze

    # train / eval step
    def train_step(self, images, labels):
        self.net.train()
        
        # Nếu dùng pretrained (Fine-tune), luôn ép BatchNorm về eval() để giữ running stats
        if self.opt.pretrained:
            for m in self.net.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

        images, labels = images.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        logits = self.net(images)
        loss = self.criterion(logits, labels)
        loss.backward()
        self.optimizer.step()
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item()
        return loss.item(), acc

    @torch.no_grad()
    def eval_step(self, images, labels):
        self.net.eval()
        images, labels = images.to(self.device), labels.to(self.device)
        logits = self.net(images)
        loss = self.criterion(logits, labels)
        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item()
        return loss.item(), acc, preds.cpu(), logits.softmax(dim=1).cpu()

    # checkpoint
    def save_networks(self, epoch, class_to_idx=None):
        state = {
            'epoch': epoch,
            'model_state_dict': self.net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.opt.is_train else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.opt.is_train else None,
            'best_val_acc': self.best_val_acc,
            'class_to_idx': class_to_idx,
            'opt': vars(self.opt),
        }
        torch.save(state, os.path.join(self.save_dir, f'epoch_{epoch}.pth'))

    def save_best(self, epoch=None, class_to_idx=None):
        state = {
            'epoch': epoch,
            'model_state_dict': self.net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.opt.is_train else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.opt.is_train else None,
            'best_val_acc': self.best_val_acc,
            'class_to_idx': class_to_idx,
            'opt': vars(self.opt),
        }
        torch.save(state, os.path.join(self.save_dir, 'best.pth'))


    def load_networks(self, name):
        load_path = os.path.join(self.save_dir, f'{name}.pth')
        if not os.path.isfile(load_path):
            raise FileNotFoundError(f'không tìm thấy checkpoint: {load_path}')
        print(f'loading model from {load_path}')
        checkpoint = torch.load(load_path, map_location=self.device)
        self.net.load_state_dict(checkpoint['model_state_dict'])
        if self.opt.is_train and checkpoint.get('optimizer_state_dict') is not None:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        return checkpoint.get('class_to_idx'), checkpoint.get('epoch', 0)
