import numpy as np
import math
import torch
import random
import os
import logging
import time


class WidthPairBatchSampler:
    """Draw configured encoder/decoder width pairs for each training batch."""

    def __init__(self, width_pairs):
        self.width_pairs = list(width_pairs)
        self.symmetric_pairs = [pair for pair in self.width_pairs if pair[0] == pair[1]]
        self.asymmetric_pairs = [pair for pair in self.width_pairs if pair[0] != pair[1]]
        self.stratified = bool(self.symmetric_pairs) and len(self.asymmetric_pairs) >= 3
        self.symmetric_queue = []
        self.asymmetric_queue = []

    @staticmethod
    def _draw(pool, queue, count):
        while len(queue) < count:
            shuffled = pool.copy()
            random.shuffle(shuffled)
            queue.extend(shuffled)
        selected = queue[:count]
        del queue[:count]
        return selected

    def sample(self):
        if not self.stratified:
            return self.width_pairs
        symmetric = self._draw(self.symmetric_pairs, self.symmetric_queue, 1)
        asymmetric = self._draw(self.asymmetric_pairs, self.asymmetric_queue, 3)
        pairs = symmetric + asymmetric
        random.shuffle(pairs)
        return pairs


class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def clear(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0


def logger_configuration(config, save_log=False, test_mode=False, logger_name="Deep joint source channel coder", log_file=None):
    # 配置 logger
    logger = logging.getLogger(logger_name)
    logger.handlers.clear()
    logger.propagate = False
    if test_mode:
        config.workdir += '_test'
    if save_log:
        makedirs(config.workdir)
        makedirs(config.samples)
        makedirs(config.models)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s] %(message)s')
    stdhandler = logging.StreamHandler()
    stdhandler.setLevel(logging.INFO)
    stdhandler.setFormatter(formatter)
    logger.addHandler(stdhandler)
    if save_log:
        filehandler = logging.FileHandler(log_file or config.log)
        filehandler.setLevel(logging.INFO)
        filehandler.setFormatter(formatter)
        logger.addHandler(filehandler)
    logger.setLevel(logging.INFO)
    config.logger = logger
    return config.logger

def makedirs(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def save_model(model, save_path):
    torch.save(model.state_dict(), save_path)


def load_pretrained(model, model_path, map_location='cpu'):
    """Load weights from a checkpoint created by the current architecture."""
    try:
        checkpoint = torch.load(model_path, map_location=map_location, weights_only=True)
    except TypeError:  # PyTorch < 2.0
        checkpoint = torch.load(model_path, map_location=map_location)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"checkpoint {model_path} is not a state dictionary")
    for wrapper_key in ('state_dict', 'model'):
        wrapped = checkpoint.get(wrapper_key)
        if isinstance(wrapped, dict):
            checkpoint = wrapped
            break

    state_dict = {}
    ignored_buffers = []
    for key, value in checkpoint.items():
        if not torch.is_tensor(value):
            continue
        clean_key = key[7:] if key.startswith('module.') else key
        if clean_key.endswith('attn_mask'):
            ignored_buffers.append(clean_key)
            continue
        state_dict[clean_key] = value

    model_state = model.state_dict()
    unexpected = sorted(set(state_dict) - set(model_state))
    mismatched = sorted(
        (key, tuple(value.shape), tuple(model_state[key].shape))
        for key, value in state_dict.items()
        if key in model_state and value.shape != model_state[key].shape
    )
    missing = sorted(set(model_state) - set(state_dict))
    derived_missing = [key for key in missing if key.endswith('attn_mask')]
    invalid_missing = sorted(set(missing) - set(derived_missing))
    if unexpected or mismatched or invalid_missing:
        details = []
        if unexpected:
            details.append(f"unexpected keys: {unexpected[:10]}")
        if invalid_missing:
            details.append(f"missing keys: {invalid_missing[:10]}")
        if mismatched:
            details.append(f"shape mismatches: {mismatched[:10]}")
        raise RuntimeError("incompatible pretrained checkpoint; " + "; ".join(details))

    model.load_state_dict(state_dict, strict=False)
    return {
        'loaded': len(state_dict),
        'ignored_buffers': sorted(ignored_buffers),
        'path': str(model_path),
    }


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)  # 为了禁止hash随机化，使得实验可复现
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
