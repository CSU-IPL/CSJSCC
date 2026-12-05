from torch.utils.data import Dataset
from PIL import Image
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from torchvision import transforms, datasets
import torch
import torch.utils.data as data
from tqdm import tqdm


NUM_DATASET_WORKERS = 8
SCALE_MIN = 0.75
SCALE_MAX = 0.95


class HR_image(Dataset):
    files = {"train": "train", "test": "test", "val": "validation"}

    def __init__(self, config, data_dir):
        self.imgs = []
        for directory in data_dir:
            self.imgs += glob(os.path.join(directory, '*.jpg'))
            self.imgs += glob(os.path.join(directory, '*.png'))
        self.preload = getattr(config, 'preload_train_images', False)
        self.preloaded_imgs = None
        if self.preload:
            preload_workers = getattr(config, 'preload_workers', NUM_DATASET_WORKERS)
            with ThreadPoolExecutor(max_workers=preload_workers) as executor:
                self.preloaded_imgs = list(tqdm(
                    executor.map(self._load_image, self.imgs),
                    total=len(self.imgs),
                    desc="Preloading train images",
                    unit="img"))
        _, self.im_height, self.im_width = config.image_dims
        self.crop_size = self.im_height
        self.image_dims = (3, self.im_height, self.im_width)
        self.transform = self._transforms()

    def _transforms(self):
        """Randomly crop to ``crop_size`` x ``crop_size`` and convert to a tensor."""
        transforms_list = [
            transforms.RandomCrop((self.im_height, self.im_width)),
            transforms.ToTensor(),
        ]
        return transforms.Compose(transforms_list)

    @staticmethod
    def _load_image(img_path):
        with Image.open(img_path) as img:
            return img.convert('RGB').copy()

    def __getitem__(self, idx):
        if self.preloaded_imgs is None:
            img = self._load_image(self.imgs[idx])
        else:
            img = self.preloaded_imgs[idx]
        return self.transform(img)

    def __len__(self):
        return len(self.imgs)


class Datasets(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.imgs = []
        for directory in self.data_dir:
            self.imgs += glob(os.path.join(directory, '*.jpg'))
            self.imgs += glob(os.path.join(directory, '*.png'))
        self.imgs.sort()

    def __getitem__(self, item):
        image_path = self.imgs[item]
        name = os.path.basename(image_path)
        image = Image.open(image_path).convert('RGB')
        self.im_height, self.im_width = image.size
        if self.im_height % 128 != 0 or self.im_width % 128 != 0:
            self.im_height -= self.im_height % 128
            self.im_width -= self.im_width % 128
        transform = transforms.Compose([
            transforms.CenterCrop((self.im_width, self.im_height)),
            transforms.ToTensor(),
        ])
        return transform(image), name

    def __len__(self):
        return len(self.imgs)


class CIFAR10(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.len = dataset.__len__()

    def __getitem__(self, item):
        return self.dataset.__getitem__(item % self.len)

    def __len__(self):
        return self.len * 10


def get_loader(args, config):
    if args.trainset == 'DIV2K':
        train_dataset = HR_image(config, config.train_data_dir)
        test_dataset = Datasets(config.test_data_dir)
    elif args.trainset == 'CIFAR10':
        dataset_ = datasets.CIFAR10
        if config.norm is True:
            transform_train = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
            transform_test = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
        else:
            transform_train = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
            ])
            transform_test = transforms.Compose([transforms.ToTensor()])

        train_dataset = dataset_(
            root=config.train_data_dir,
            train=True,
            transform=transform_train,
            download=False,
        )
        test_dataset = dataset_(
            root=config.test_data_dir,
            train=False,
            transform=transform_test,
            download=False,
        )
        train_dataset = CIFAR10(train_dataset)
    else:
        train_dataset = Datasets(config.train_data_dir)
        test_dataset = Datasets(config.test_data_dir)

    def worker_init_fn_seed(worker_id):
        np.random.seed(10 + worker_id)

    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        num_workers=NUM_DATASET_WORKERS,
        pin_memory=True,
        batch_size=config.batch_size,
        worker_init_fn=worker_init_fn_seed,
        shuffle=True,
        drop_last=True,
        persistent_workers=True,
    )
    if args.trainset == 'CIFAR10':
        test_loader = data.DataLoader(
            dataset=test_dataset,
            batch_size=1024,
            shuffle=False,
        )
    else:
        test_loader = torch.utils.data.DataLoader(
            dataset=test_dataset,
            batch_size=1,
            shuffle=False,
        )

    return train_loader, test_loader
