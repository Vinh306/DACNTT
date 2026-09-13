import argparse
import os, sys
import torch
CLASSIFIER_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CLASSIFIER_ROOT not in sys.path:
    sys.path.insert(0, CLASSIFIER_ROOT)

from utils.util import mkdirs


class BaseOptions:
    """Các tham số dùng chung cho cả train.py và test.py.
    (--dataroot, --name, --checkpoints_dir, --preprocess, --load_size,
    --crop_size, --batch_size, --gpu_ids, --continue_train, --epoch,
    --epoch_count, --save_epoch_freq).
    """

    def __init__(self):
        self.initialized = False
        self.is_train = True
        self.phase = 'train'

    def initialize(self, parser):
        # dữ liệu / thí nghiệm 
        parser.add_argument('--dataroot', required=True,
                             help='đường dẫn thư mục dataset. Cấu trúc:\n'
                                  '  dataroot/train/<ten_class>/*.jpg\n'
                                  '  dataroot/val/<ten_class>/*.jpg  \n'
                                  '  dataroot/test/<ten_class>/*.jpg ')
        parser.add_argument('--name', type=str, default='experiment_name',
                             help='tên experiment, dùng để tạo thư mục con trong '
                                  '--checkpoints_dir để lưu model/log')
        parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints',
                             help='thư mục lưu checkpoint model')
        parser.add_argument('--gpu_ids', type=str, default='0',
                             help='vd: "0"  "0,1"  hoặc "-1" để chạy CPU')

        # kiến trúc model 
        parser.add_argument('--model_name', type=str, default='mobilenetv4_conv_small',
                             help='tên model mobilenet trong thư viện timm: '
                                  'mobilenetv4_conv_small / mobilenetv4_conv_medium / '
                                  'mobilenetv4_conv_large / mobilenetv4_hybrid_medium')
        parser.add_argument('--num_classes', type=int, default=4,
                             help='số lớp đầu ra')
        parser.add_argument('--pretrained', action='store_true',
                             help='khởi tạo backbone từ trọng số pretrained ImageNet')
        parser.add_argument('--in_chans', type=int, default=3,
                             help='số kênh ảnh đầu vào (3 = RGB, 1 = grayscale thật)')

        # tiền xử lý ảnh 
        parser.add_argument('--preprocess', type=str, default='resize_and_crop',
                             choices=['resize_and_crop', 'resize', 'center_crop', 'none'],
                             help='pipeline tiền xử lý ảnh trước khi đưa vào mạng')
        parser.add_argument('--load_size', type=int, default=256,
                             help='resize ảnh về kích thước này trước khi crop')
        parser.add_argument('--crop_size', type=int, default=224,
                             help='kích thước crop vuông cuối cùng đưa vào mạng')
        parser.add_argument('--no_flip', action='store_true',
                             help='tắt augmentation lật ngang (chỉ áp dụng cho tập train)')
        parser.add_argument('--grayscale', action='store_true',
                             help='chuyển ảnh sang grayscale (vẫn giữ số kênh = --in_chans)')

        # dataloader 
        parser.add_argument('--batch_size', type=int, default=32)
        parser.add_argument('--num_threads', type=int, default=4,
                             help='số worker cho DataLoader')
        parser.add_argument('--serial_batches', action='store_true',
                             help='tắt shuffle dữ liệu (debug)')
        parser.add_argument('--val_split', type=float, default=0.15,
                             help='tỉ lệ tách ra làm validation từ tập train '
                                  'khi dataroot/val không tồn tại')
        parser.add_argument('--seed', type=int, default=42)

        self.initialized = True
        return parser

    def gather_options(self):
        parser = argparse.ArgumentParser(
            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        parser = self.initialize(parser)
        self.parser = parser
        return parser.parse_args()

    def print_options(self, opt):
        message = 'Options\n'
        for k, v in sorted(vars(opt).items()):
            default = self.parser.get_default(k)
            comment = f'\t[default: {default}]' if v != default else ''
            message += f'{k:>22}: {str(v):<30}{comment}\n'
        message += 'End'
        print(message)

        expr_dir = os.path.join(opt.checkpoints_dir, opt.name)
        mkdirs(expr_dir)
        file_name = os.path.join(expr_dir, f'{opt.phase}_opt.txt')
        with open(file_name, 'a', encoding='utf-8') as f:
            f.write(message + '\n')

    def parse(self):
        opt = self.gather_options()
        opt.is_train = self.is_train
        opt.phase = self.phase

        str_ids = opt.gpu_ids.split(',')
        opt.gpu_ids = [int(s) for s in str_ids if int(s) >= 0]
        if opt.gpu_ids and torch.cuda.is_available():
            torch.cuda.set_device(opt.gpu_ids[0])
        else:
            opt.gpu_ids = []

        self.print_options(opt)
        self.opt = opt
        return opt
