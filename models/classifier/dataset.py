import os
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets


def get_transform(opt, split):
    """ transform theo --preprocess / --load_size / --crop_size.
        split='train' bật thêm augmentation (flip, rotation).
        split = ('val'/'test') chỉ resize/crop trung tâm, không augmentation.
    """
    transform_list = []

    if opt.preprocess == 'resize_and_crop':
        transform_list.append(transforms.Resize((opt.load_size, opt.load_size)))
        if split == 'train':
            transform_list.append(transforms.RandomCrop(opt.crop_size))
        else:
            transform_list.append(transforms.CenterCrop(opt.crop_size))
    elif opt.preprocess == 'resize':
        transform_list.append(transforms.Resize((opt.crop_size, opt.crop_size)))
    elif opt.preprocess == 'center_crop':
        transform_list.append(transforms.Resize((opt.load_size, opt.load_size)))
        transform_list.append(transforms.CenterCrop(opt.crop_size))
    elif opt.preprocess == 'none':
        pass

    if opt.grayscale:
        transform_list.append(transforms.Grayscale(num_output_channels=opt.in_chans))

    if split == 'train' and not opt.no_flip:
        transform_list.append(transforms.RandomHorizontalFlip())
        transform_list.append(transforms.RandomRotation(10))

    transform_list.append(transforms.ToTensor())

    if opt.in_chans == 3:
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    else:
        mean, std = [0.5] * opt.in_chans, [0.5] * opt.in_chans
    transform_list.append(transforms.Normalize(mean, std))

    return transforms.Compose(transform_list)


def create_dataloaders(opt):
    """Tạo DataLoader train/val (hoặc test) từ opt.dataroot."""
    eval_tf = get_transform(opt, 'val')
    loaders = {}

    # 1. Nếu đang ở chế độ TEST: Chỉ cần thư mục split được chỉ định (mặc định là 'test')
    if not opt.is_train:
        target_dir = os.path.join(opt.dataroot, opt.split)
        if not os.path.isdir(target_dir):
            raise FileNotFoundError(f'Không tìm thấy thư mục split "{opt.split}" trong {opt.dataroot}')
        test_set = datasets.ImageFolder(target_dir, transform=eval_tf)
        loaders[opt.split] = DataLoader(
            test_set, batch_size=opt.batch_size,
            shuffle=False, num_workers=opt.num_threads, pin_memory=True
        )
        return loaders, test_set.class_to_idx

    # 2. Nếu đang ở chế độ TRAIN: Bắt buộc phải có thư mục train
    train_dir = os.path.join(opt.dataroot, 'train')
    val_dir = os.path.join(opt.dataroot, 'val')
    test_dir = os.path.join(opt.dataroot, 'test')

    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f'Không tìm thấy thư mục "train" trong {opt.dataroot}')

    train_tf = get_transform(opt, 'train')
    full_train = datasets.ImageFolder(train_dir, transform=train_tf)
    class_to_idx = full_train.class_to_idx

    if os.path.isdir(val_dir):
        train_set = full_train
        val_set = datasets.ImageFolder(val_dir, transform=eval_tf)
    else:
        g = torch.Generator().manual_seed(opt.seed)
        n_val = int(len(full_train) * opt.val_split)
        n_train = len(full_train) - n_val
        train_subset, val_subset = random_split(full_train, [n_train, n_val], generator=g)
        val_base = datasets.ImageFolder(train_dir, transform=eval_tf)
        val_subset.dataset = val_base
        train_set, val_set = train_subset, val_subset

    # Tránh drop_last=True nếu tổng số ảnh nhỏ hơn batch_size
    should_drop_last = len(train_set) >= opt.batch_size

    loaders = {
        'train': DataLoader(train_set, batch_size=opt.batch_size,
                             shuffle=not opt.serial_batches,
                             num_workers=opt.num_threads, pin_memory=True, drop_last=should_drop_last),
        'val': DataLoader(val_set, batch_size=opt.batch_size,
                           shuffle=False, num_workers=opt.num_threads, pin_memory=True),
    }

    if os.path.isdir(test_dir):
        test_set = datasets.ImageFolder(test_dir, transform=eval_tf)
        loaders['test'] = DataLoader(test_set, batch_size=opt.batch_size,
                                      shuffle=False, num_workers=opt.num_threads, pin_memory=True)

    return loaders, class_to_idx

