# -*- coding: utf-8 -*-
import os
import glob
import random
import torch
import config

class SyntheticEpisodeDataset:
    """合成小样本数据：类间原型接近、类内噪声与域漂移较大，避免任务过易触顶。

    - 原型间距缩小（prototype_scale），类间更重叠；
    - 类内噪声、纹理块扰动较大；
    - 每个样本随机叠加一个通道域偏移，模拟支持集/查询集的分布漂移。
    """

    def __init__(self, n_classes, per_class, img_size=config.IMG_SIZE,
                 channels=config.IN_CHANNELS, prototype_scale=0.45,
                 noise_scale=0.7, drift=1.0, seed=0):
        self.n_classes = n_classes
        self.per_class = per_class
        self.img_size = img_size
        self.channels = channels
        self.prototype_scale = prototype_scale
        self.noise_scale = noise_scale
        self.drift = drift

        g = torch.Generator().manual_seed(seed)
        # 共享基线 + 小幅度类间原型，使类间更接近
        self.base = torch.randn(channels, img_size, img_size, generator=g) * 0.3
        self.prototypes = torch.randn(n_classes, channels, img_size, img_size,
                                      generator=g) * prototype_scale
        self.class_bias = torch.randn(n_classes, channels, 1, 1, generator=g) * 0.3
        self.samples = []
        for c in range(n_classes):
            for _ in range(per_class):
                self.samples.append(c)

    def __len__(self):
        return self.n_classes * self.per_class

    def __getitem__(self, idx):
        c = self.samples[idx]
        # 类内噪声
        noise = torch.randn(self.channels, self.img_size, self.img_size) * self.noise_scale
        # 样本级随机域偏移（亮度/通道偏移），制造支持/查询分布差
        domain_shift = torch.randn(self.channels, 1, 1) * 0.25
        img = (self.base + self.prototypes[c] + self.class_bias[c]
               + noise + domain_shift)
        center = self.img_size // 2
        patch = torch.randn(self.channels, 6, 6) * self.drift
        img[:, center - 3:center + 3, center - 3:center + 3] += patch
        img = torch.clamp(img, -3.0, 3.0)
        return img, c

class RealEpisodeDataset:
    EXT = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    def __init__(self, root, split, img_size=config.IMG_SIZE, train=False):
        self.root = os.path.join(root, split)
        self.img_size = img_size
        self.train = train
        self.samples = []
        self.classes = sorted(d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d)))
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        for name in self.classes:
            cdir = os.path.join(self.root, name)
            for ext in self.EXT:
                for p in glob.glob(os.path.join(cdir, ext)):
                    self.samples.append((p, self.class_to_idx[name]))
        self._transform = self._build_transform()

    def _build_transform(self):
        try:
            from torchvision import transforms
            mean, std = [0.5] * config.IN_CHANNELS, [0.5] * config.IN_CHANNELS
            if self.train:
                return transforms.Compose([
                    transforms.Resize((self.img_size + 8, self.img_size + 8)),
                    transforms.RandomCrop(self.img_size),
                    transforms.RandomHorizontalFlip(),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std)])
            return transforms.Compose([transforms.Resize((self.img_size, self.img_size)),
                                       transforms.ToTensor(), transforms.Normalize(mean, std)])
        except Exception:
            return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, c = self.samples[idx]
        try:
            from PIL import Image
            img = Image.open(path).convert("RGB")
            if self._transform is not None:
                arr = self._transform(img)
            else:
                import numpy as np
                img = img.resize((self.img_size, self.img_size))
                arr = torch.from_numpy(np.asarray(img)).float() / 255.0
                arr = arr.permute(2, 0, 1)
                arr = (arr - 0.5) / 0.5
            if config.IN_CHANNELS == 1 and arr.size(0) == 3:
                arr = arr.mean(dim=0, keepdim=True)
            return arr, c
        except Exception:
            return torch.zeros(config.IN_CHANNELS, self.img_size, self.img_size), c

class EpisodeSampler:
    def __init__(self, dataset, n_way=config.N_WAY, n_shot=config.N_SHOT, n_query=config.N_QUERY, seed=0):
        self.dataset = dataset
        self.n_way = n_way
        self.n_shot = n_shot
        self.n_query = n_query
        self.g = random.Random(seed)
        self.class_to_indices = {}
        for idx in range(len(dataset)):
            _, c = dataset[idx] if hasattr(dataset, "__getitem__") else (None, idx)
            self.class_to_indices.setdefault(c, []).append(idx)

    def sample(self):
        classes = self.g.sample(list(self.class_to_indices.keys()), self.n_way)
        support_x, support_y, query_x, query_y = [], [], [], []
        for new_c, c in enumerate(classes):
            idxs = self.g.sample(self.class_to_indices[c], min(self.n_shot + self.n_query, len(self.class_to_indices[c])))
            s_idxs = idxs[:self.n_shot]
            q_idxs = idxs[self.n_shot:self.n_shot + self.n_query]
            for i in s_idxs:
                x, _ = self.dataset[i]
                support_x.append(x); support_y.append(new_c)
            for i in q_idxs:
                x, _ = self.dataset[i]
                query_x.append(x); query_y.append(new_c)
        return torch.stack(support_x), torch.tensor(support_y, dtype=torch.long), torch.stack(query_x), torch.tensor(query_y, dtype=torch.long)

def build_datasets(real_dir=config.REAL_DATA_DIR):
    if real_dir and os.path.isdir(real_dir):
        train_ds = RealEpisodeDataset(real_dir, "train", train=True)
        val_ds = RealEpisodeDataset(real_dir, "val", train=False)
        test_ds = RealEpisodeDataset(real_dir, "test", train=False)
        source = "real"
    else:
        train_ds = SyntheticEpisodeDataset(config.SYNTH_TRAIN_CLASSES, config.SYNTH_PER_CLASS, seed=1)
        val_ds = SyntheticEpisodeDataset(config.SYNTH_VAL_CLASSES, config.SYNTH_PER_CLASS, seed=2)
        test_ds = SyntheticEpisodeDataset(config.SYNTH_TEST_CLASSES, config.SYNTH_PER_CLASS, seed=3)
        source = "synthetic"

    return EpisodeSampler(train_ds, seed=11), EpisodeSampler(val_ds, seed=22), EpisodeSampler(test_ds, seed=33), source