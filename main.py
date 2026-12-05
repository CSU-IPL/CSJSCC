import os

# Respect per-process GPU selection (for example, CUDA_VISIBLE_DEVICES=2).
# Fall back to GPU 0 only when the caller did not choose a device.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch.optim as optim
from net.network import SwinJSCC
from data.datasets import get_loader
from utils import *

# torch.backends.cudnn.benchmark = True
import torch
from datetime import datetime
import torch.nn as nn
import argparse
import random
from loss.distortion import *
import time
import torchvision

parser = argparse.ArgumentParser(description='SwinJSCC')
parser.add_argument('--training', action='store_true', help='training or testing')
parser.add_argument('--trainset', type=str, default='DIV2K', choices=['CIFAR10', 'DIV2K'], help='train dataset name')
parser.add_argument('--testset', type=str, default='kodak', choices=['kodak'], help='specify the testset for HR models')
parser.add_argument('--distortion-metric', type=str, default='MSE', choices=['MSE', 'MS-SSIM'], help='evaluation metrics')
parser.add_argument('--model',
                    type=str,
                    default='SwinJSCC_w/_SA',
                    choices=['SwinJSCC_w/o_SA', 'SwinJSCC_w/o_SAandRA', 'SwinJSCC_w/_SA'],
                    help='SwinJSCC model with or without channel-state adaptation')
parser.add_argument('--channel-type', type=str, default='awgn', choices=['awgn', 'rayleigh'], help='wireless channel model, awgn or rayleigh')
parser.add_argument('--C', type=int, default=96, help='fixed bottleneck dimension')
parser.add_argument('--multiple-snr', type=str, default='10', help='random or fixed snr')
parser.add_argument('--model_size', type=str, default='base',
                    choices=['nano', 'tiny', 'small', 'base', 'large'],
                    help='SwinJSCC model size (nano and tiny are available for DIV2K)')
parser.add_argument('--widths', type=str, default='0.25,0.5,0.75,1.0',
                    help='comma-separated shared-backbone widths chosen from 0.25,0.5,0.75,1.0')
parser.add_argument('--width-pairs', type=str, default=None,
                    help="eligible encoder:decoder pairs, or 'all'; defaults to symmetric pairs")
parser.add_argument('--pretrained', type=str, default=None,
                    help='current-architecture stage weights used to initialize training/testing')
parser.add_argument('--preload-train-images', action='store_true', help='preload HR training images into CPU memory')
parser.add_argument('--preload-workers', type=int, default=8, help='number of threads used to preload HR training images')
args = parser.parse_args()

if args.trainset == 'CIFAR10' and args.model_size == 'nano':
    raise ValueError("--model_size nano is only available for the DIV2K four-stage model")


class config():
    seed = 42
    pass_channel = True
    CUDA = True
    device = torch.device("cuda:0")
    norm = False
    # logger
    print_step = 100
    plot_step = 10000
    filename = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    workdir = './history/{}'.format(filename)
    log = workdir + '/Log_{}.log'.format(filename)
    samples = workdir + '/samples'
    models = workdir + '/models'
    train_log = workdir + '/train_{}.log'.format(filename)
    test_log = workdir + '/test_{}.log'.format(filename)
    log = train_log
    logger = None

    # training details
    normalize = False
    preload_train_images = args.preload_train_images
    preload_workers = args.preload_workers
    learning_rate = 0.0001
    tot_epoch = 4000

    if args.trainset == 'CIFAR10':
        save_model_freq = 5
        image_dims = (3, 32, 32)
        train_data_dir = "../dataset/cifar10"
        test_data_dir = "../dataset/cifar10"
        batch_size = 128
        downsample = 2
        channel_number = args.C
        encoder_kwargs = dict(
            model=args.model,
            img_size=(image_dims[1], image_dims[2]),
            patch_size=2,
            in_chans=3,
            embed_dims=[128, 256],
            depths=[2, 4],
            num_heads=[4, 8],
            C=channel_number,
            window_size=2,
            mlp_ratio=4.,
            qkv_bias=True,
            qk_scale=None,
            norm_layer=nn.LayerNorm,
            patch_norm=True,
        )
        decoder_kwargs = dict(
            model=args.model,
            img_size=(image_dims[1], image_dims[2]),
            embed_dims=[256, 128],
            depths=[4, 2],
            num_heads=[8, 4],
            C=channel_number,
            window_size=2,
            mlp_ratio=4.,
            qkv_bias=True,
            qk_scale=None,
            norm_layer=nn.LayerNorm,
            patch_norm=True,
        )
    elif args.trainset == 'DIV2K':
        save_model_freq = 100
        image_dims = (3, 128, 128)
        test_data_dir = ["../dataset/kodak_test"]

        train_data_dir = [
            "../dataset/DIV2K_train_HR"
        ]
        batch_size = 16
        downsample = 4
        channel_number = args.C

        if args.model_size == 'nano':
            encoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                patch_size=2,
                in_chans=3,
                embed_dims=[64, 96, 128, 160],
                depths=[1, 1, 2, 1],
                num_heads=[4, 4, 8, 8],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )
            decoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                embed_dims=[160, 128, 96, 64],
                depths=[1, 2, 1, 1],
                num_heads=[8, 8, 4, 4],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )
        elif args.model_size == 'tiny':
            encoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                patch_size=2,
                in_chans=3,
                embed_dims=[96, 144, 192, 240],
                depths=[2, 2, 2, 2],
                # Every active width (0.25/0.5/0.75/1.0) must remain
                # divisible by its stage's head count.
                num_heads=[3, 4, 6, 4],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )
            decoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                embed_dims=[240, 192, 144, 96],
                depths=[2, 2, 2, 2],
                num_heads=[4, 6, 4, 3],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )
        elif args.model_size == 'small':
            encoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                patch_size=2,
                in_chans=3,
                embed_dims=[128, 192, 256, 320],
                depths=[2, 2, 2, 2],
                num_heads=[4, 6, 8, 10],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )
            decoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                embed_dims=[320, 256, 192, 128],
                depths=[2, 2, 2, 2],
                num_heads=[10, 8, 6, 4],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )
        elif args.model_size == 'base':
            encoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                patch_size=2,
                in_chans=3,
                embed_dims=[128, 192, 256, 320],
                depths=[2, 2, 6, 2],
                num_heads=[4, 6, 8, 10],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )
            decoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                embed_dims=[320, 256, 192, 128],
                depths=[2, 6, 2, 2],
                num_heads=[10, 8, 6, 4],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )
        elif args.model_size == 'large':
            encoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                patch_size=2,
                in_chans=3,
                embed_dims=[128, 192, 256, 320],
                depths=[2, 2, 18, 2],
                num_heads=[4, 6, 8, 10],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )
            decoder_kwargs = dict(
                model=args.model,
                img_size=(image_dims[1], image_dims[2]),
                embed_dims=[320, 256, 192, 128],
                depths=[2, 18, 2, 2],
                num_heads=[10, 8, 6, 4],
                C=channel_number,
                window_size=8,
                mlp_ratio=4.,
                qkv_bias=True,
                qk_scale=None,
                norm_layer=nn.LayerNorm,
                patch_norm=True,
            )


if args.trainset == 'CIFAR10':
    CalcuSSIM = MS_SSIM(window_size=3, data_range=1., levels=4, channel=3).to(config.device)
else:
    CalcuSSIM = MS_SSIM(data_range=1., levels=4, channel=3).to(config.device)


def train_one_epoch(args):
    net.train()
    width_metrics = {
        pair: {name: AverageMeter() for name in ('loss', 'psnr', 'msssim', 'cbr', 'snr')}
        for pair in net.width_pairs
    }
    elapsed = AverageMeter()
    global global_step
    for batch_idx, batch in enumerate(train_loader):
        start_time = time.time()
        global_step += 1
        input = batch[0] if args.trainset == 'CIFAR10' else batch
        input = input.to(config.device, non_blocking=True)
        sampled_snr = random.choice(net.multiple_snr)
        batch_width_pairs = width_pair_sampler.sample()
        # All width paths in this batch reuse one channel realization. The
        # dictionary is recreated for every batch, so different batches remain
        # statistically independent while width differences are compared at
        # the same SNR and noise sample.
        shared_channel_noise = {}
        optimizer.zero_grad()
        for encoder_width, decoder_width in batch_width_pairs:
            recon_image, CBR, SNR, mse, loss_G = net(
                input,
                sampled_snr,
                encoder_width,
                decoder_width,
                shared_noise=shared_channel_noise,
            )
            loss_G.backward()
            meters = width_metrics[(encoder_width, decoder_width)]
            meters['loss'].update(loss_G.item())
            meters['cbr'].update(CBR)
            meters['snr'].update(SNR)
            if mse.item() > 0:
                psnr = 10 * (torch.log(255. * 255. / mse) / np.log(10))
                meters['psnr'].update(psnr.item())
                msssim = 1 - CalcuSSIM(input, recon_image.clamp(0., 1.)).mean().item()
                meters['msssim'].update(msssim)
        optimizer.step()
        elapsed.update(time.time() - start_time)

        if (global_step % config.print_step) == 0:
            process = (global_step % train_loader.__len__()) / train_loader.__len__() * 100.0
            prefix = (f'Epoch {epoch} | Step '
                      f'[{global_step % train_loader.__len__()}/{train_loader.__len__()}={process:.2f}%] '
                      f'| Time {elapsed.val:.3f} | Lr {cur_lr}')
            logger.info(prefix)
            for (encoder_width, decoder_width), meters in width_metrics.items():
                logger.info(
                    f'Width E{encoder_width:.2f}/D{decoder_width:.2f} '
                    f'| Loss {meters["loss"].avg:.3f} '
                    f'| CBR {meters["cbr"].avg:.4f} | SNR {meters["snr"].avg:.1f} '
                    f'| PSNR {meters["psnr"].avg:.3f} | MSSSIM {meters["msssim"].avg:.3f}')
                for meter in meters.values():
                    meter.clear()
            elapsed.clear()


def test(epoch=None):
    config.isTrain = False
    net.eval()
    multiple_snr = [int(value) for value in args.multiple_snr.split(',')]
    shape = (len(multiple_snr), 1)
    results = {
        pair: {name: np.zeros(shape) for name in ('snr', 'cbr', 'psnr', 'msssim')}
        for pair in net.width_pairs
    }
    for encoder_width, decoder_width in net.width_pairs:
        for i, requested_snr in enumerate(multiple_snr):
            for j in range(shape[1]):
                meters = {name: AverageMeter() for name in ('snr', 'cbr', 'psnr', 'msssim')}
                with torch.no_grad():
                    for batch in test_loader:
                        input = batch[0]
                        input = input.to(config.device, non_blocking=True)
                        recon_image, CBR, SNR, mse, _ = net(
                            input, requested_snr, encoder_width, decoder_width)
                        meters['cbr'].update(CBR)
                        meters['snr'].update(SNR)
                        if mse.item() > 0:
                            psnr = 10 * (torch.log(255. * 255. / mse) / np.log(10))
                            meters['psnr'].update(psnr.item())
                            msssim = 1 - CalcuSSIM(input, recon_image.clamp(0., 1.)).mean().item()
                            meters['msssim'].update(msssim)
                for name, meter in meters.items():
                    results[(encoder_width, decoder_width)][name][i, j] = meter.avg

    epoch_info = "test" if epoch is None else epoch
    test_logger.info(f"Epoch {epoch_info}")
    for (encoder_width, decoder_width), width_results in results.items():
        test_logger.info(f"Width encoder={encoder_width:.2f}, decoder={decoder_width:.2f}")
        test_logger.info(f"SNR: {width_results['snr'].tolist()}")
        test_logger.info(f"CBR: {width_results['cbr'].tolist()}")
        test_logger.info(f"PSNR: {width_results['psnr'].tolist()}")
        test_logger.info(f"MS-SSIM: {width_results['msssim'].tolist()}")
    test_logger.info("Finish Test!")


if __name__ == '__main__':
    seed_torch()
    logger = logger_configuration(config, save_log=True, logger_name="SwinJSCC train", log_file=config.train_log)
    test_logger = logger_configuration(config, save_log=True, logger_name="SwinJSCC test", log_file=config.test_log)
    config.logger = logger
    logger.info(config.__dict__)
    torch.manual_seed(seed=config.seed)
    net = SwinJSCC(args, config)
    width_pair_sampler = WidthPairBatchSampler(net.width_pairs)
    if args.pretrained:
        load_result = load_pretrained(net, args.pretrained, map_location='cpu')
        logger.info(f"Loaded {load_result['loaded']} tensors from {load_result['path']}")
        if load_result['ignored_buffers']:
            logger.info(f"Regenerated {len(load_result['ignored_buffers'])} resolution-dependent attention masks")
    net = net.to(config.device)
    model_params = [{'params': net.parameters(), 'lr': 0.0001}]
    train_loader, test_loader = get_loader(args, config)
    cur_lr = config.learning_rate
    optimizer = optim.Adam(model_params, lr=cur_lr)
    global_step = 0
    steps_epoch = global_step // train_loader.__len__()
    if args.training:
        for epoch in range(steps_epoch, config.tot_epoch):
            train_one_epoch(args)
            if (epoch + 1) % config.save_model_freq == 0:
                save_model(net, save_path=config.models + '/{}_EP{}.model'.format(config.filename, epoch + 1))
                test(epoch + 1)
    else:
        test()
