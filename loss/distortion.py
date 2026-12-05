import torch
import torch.nn.functional as F


@torch.jit.script
def create_window(window_size: int, sigma: float, channel: int):
    """Create a one-dimensional Gaussian kernel."""
    coords = torch.arange(window_size, dtype=torch.float)
    coords -= window_size // 2
    kernel = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    return kernel.reshape(1, 1, 1, -1).repeat(channel, 1, 1, 1)


@torch.jit.script
def _gaussian_filter(x, window_1d, use_padding: bool):
    """Blur an image batch with a separable one-dimensional kernel."""
    channels = x.shape[1]
    padding = 0
    if use_padding:
        padding = window_1d.shape[3] // 2
    out = F.conv2d(x, window_1d, stride=1, padding=(0, padding), groups=channels)
    return F.conv2d(
        out,
        window_1d.transpose(2, 3),
        stride=1,
        padding=(padding, 0),
        groups=channels,
    )


@torch.jit.script
def ssim(x, y, window, data_range: float, use_padding: bool = False):
    """Calculate the structural similarity index for two image batches."""
    k1 = 0.01
    k2 = 0.03
    compensation = 1.0
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    mu1 = _gaussian_filter(x, window, use_padding)
    mu2 = _gaussian_filter(y, window, use_padding)
    sigma1_sq = _gaussian_filter(x * x, window, use_padding)
    sigma2_sq = _gaussian_filter(y * y, window, use_padding)
    sigma12 = _gaussian_filter(x * y, window, use_padding)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = compensation * (sigma1_sq - mu1_sq)
    sigma2_sq = compensation * (sigma2_sq - mu2_sq)
    sigma12 = compensation * (sigma12 - mu1_mu2)

    cs_map = (2 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    cs_map = F.relu(cs_map)
    ssim_map = ((2 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)) * cs_map
    return ssim_map.mean(dim=(1, 2, 3)), cs_map.mean(dim=(1, 2, 3))


@torch.jit.script
def ms_ssim(
    x,
    y,
    window,
    data_range: float,
    weights,
    use_padding: bool = False,
    eps: float = 1e-8,
):
    """Calculate multi-scale structural similarity."""
    weights = weights[:, None]
    levels = weights.shape[0]
    values = []
    for index in range(levels):
        similarity, contrast = ssim(
            x,
            y,
            window=window,
            data_range=data_range,
            use_padding=use_padding,
        )
        if index < levels - 1:
            values.append(contrast)
            x = F.avg_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)
            y = F.avg_pool2d(y, kernel_size=2, stride=2, ceil_mode=True)
        else:
            values.append(similarity)

    stacked = torch.stack(values, dim=0).clamp_min(eps)
    return torch.prod(
        stacked[:-1] ** weights[:-1] * stacked[-1:] ** weights[-1:],
        dim=0,
    )


class SSIM(torch.jit.ScriptModule):
    __constants__ = ['data_range', 'use_padding']

    def __init__(
        self,
        window_size=11,
        window_sigma=1.5,
        data_range=255.0,
        channel=3,
        use_padding=False,
    ):
        super().__init__()
        assert window_size % 2 == 1, 'Window size must be odd.'
        self.register_buffer(
            'window', create_window(window_size, window_sigma, channel)
        )
        self.data_range = data_range
        self.use_padding = use_padding

    @torch.jit.script_method
    def forward(self, x, y):
        result = ssim(
            x,
            y,
            window=self.window,
            data_range=self.data_range,
            use_padding=self.use_padding,
        )
        return result[0]


class MS_SSIM(torch.jit.ScriptModule):
    __constants__ = ['data_range', 'use_padding', 'eps']

    def __init__(
        self,
        window_size=11,
        window_sigma=1.5,
        data_range=1.0,
        channel=3,
        use_padding=False,
        weights=None,
        levels=None,
        eps=1e-8,
    ):
        super().__init__()
        assert window_size % 2 == 1, 'Window size must be odd.'
        self.data_range = data_range
        self.use_padding = use_padding
        self.eps = eps
        self.register_buffer(
            'window', create_window(window_size, window_sigma, channel)
        )
        if weights is None:
            weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
        weights_tensor = torch.tensor(weights, dtype=torch.float)
        if levels is not None:
            weights_tensor = weights_tensor[:levels]
            weights_tensor = weights_tensor / weights_tensor.sum()
        self.register_buffer('weights', weights_tensor)

    @torch.jit.script_method
    def forward(self, x, y):
        return 1 - ms_ssim(
            x,
            y,
            window=self.window,
            data_range=self.data_range,
            weights=self.weights,
            use_padding=self.use_padding,
            eps=self.eps,
        )


class MSE(torch.nn.Module):
    def __init__(self, normalization=True):
        super().__init__()
        self.squared_difference = torch.nn.MSELoss(reduction='none')
        self.normalization = normalization

    def forward(self, x, y):
        if self.normalization:
            x = (x + 1) / 2
            y = (y + 1) / 2
        return torch.mean(self.squared_difference(x * 255.0, y * 255.0))


class Distortion(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        if args.distortion_metric == 'MSE':
            self.dist = MSE(normalization=False)
        elif args.distortion_metric == 'SSIM':
            self.dist = SSIM()
        elif args.distortion_metric == 'MS-SSIM':
            if args.trainset == 'CIFAR10':
                self.dist = MS_SSIM(
                    window_size=3,
                    data_range=1.0,
                    levels=4,
                    channel=3,
                )
            else:
                self.dist = MS_SSIM(data_range=1.0, levels=4, channel=3)
        else:
            raise ValueError(f"Unknown distortion type: {args.distortion_metric}")

    def forward(self, x, y, normalization=False):
        return self.dist.forward(x, y).mean()


if __name__ == '__main__':
    image_a = (
        torch.randint(0, 255, [4, 3, 256, 128], dtype=torch.float32) / 255.0
    ).cuda()
    image_b = (
        torch.randint(0, 255, [4, 3, 256, 128], dtype=torch.float32) / 255.0
    ).cuda()
    criterion = MS_SSIM(data_range=1.0, levels=4, channel=3).cuda()
    print(criterion(image_a, image_b))
