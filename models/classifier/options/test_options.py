from .base_options import BaseOptions


class TestOptions(BaseOptions):
    """Tham số chỉ dùng khi test/inference."""

    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        parser.add_argument('--epoch', type=str, default='best',
                             help='checkpoint cần load: "latest", "best", hoặc số epoch')
        parser.add_argument('--results_dir', type=str, default='./results',
                             help='thư mục lưu confusion matrix / classification report')
        parser.add_argument('--split', type=str, default='test',
                             choices=['test', 'val', 'train'],
                             help='chạy inference trên split nào')

        parser.set_defaults(serial_batches=True)
        self.is_train = False
        self.phase = 'test'
        return parser
