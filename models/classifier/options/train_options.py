from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    """Tham số chỉ dùng khi train."""

    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)

        # lịch trình training 
        parser.add_argument('--n_epochs', type=int, default=50,
                             help='số epoch giữ nguyên learning rate ban đầu')
        parser.add_argument('--n_epochs_decay', type=int, default=50,
                             help='số epoch để giảm tuyến tính learning rate về 0')
        parser.add_argument('--epoch_count', type=int, default=1,
                             help='epoch bắt đầu đếm, hữu ích khi dùng --continue_train')
        parser.add_argument('--lr', type=float, default=1e-4, help='learning rate ban đầu')
        parser.add_argument('--lr_policy', type=str, default='linear',
                             choices=['linear', 'step', 'cosine', 'plateau'],
                             help='chiến lược điều chỉnh learning rate')
        parser.add_argument('--lr_decay_iters', type=int, default=30,
                             help='nhân lr với 0.1 mỗi lr_decay_iters epoch (dùng cho policy=step)')
        parser.add_argument('--optimizer', type=str, default='adamw',
                             choices=['adam', 'adamw', 'sgd'])
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        parser.add_argument('--momentum', type=float, default=0.9, help='dùng khi optimizer=sgd')
        parser.add_argument('--label_smoothing', type=float, default=0.0)
        parser.add_argument('--freeze_backbone_epochs', type=int, default=0,
                             help='số epoch đầu chỉ train classifier head, đóng băng backbone')

        # checkpoint / log 
        parser.add_argument('--save_epoch_freq', type=int, default=5,
                             help='tần suất (theo epoch) lưu checkpoint đánh số')
        parser.add_argument('--save_latest_freq', type=int, default=1,
                             help='tần suất (theo epoch) cập nhật checkpoint "latest"')
        parser.add_argument('--print_freq', type=int, default=50,
                             help='tần suất (theo iteration) in loss/acc ra console')
        parser.add_argument('--continue_train', action='store_true',
                             help='resume training từ checkpoint --epoch')
        parser.add_argument('--epoch', type=str, default='latest',
                             help='checkpoint để resume khi bật --continue_train '
                                  '("latest", "best", hoặc số epoch cụ thể như "40")')
        parser.add_argument('--use_tensorboard', action='store_true',
                             help='ghi log train/val loss-acc ra TensorBoard')

        self.is_train = True
        self.phase = 'train'
        return parser
