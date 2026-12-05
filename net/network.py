from net.decoder import *
from net.encoder import *
from net.modules import check_width_ratio
from loss.distortion import Distortion
from net.channel import Channel
from random import choice
import torch
import torch.nn as nn


class SwinJSCC(nn.Module):
    def __init__(self, args, config):
        super(SwinJSCC, self).__init__()
        self.config = config
        self.channel_dim = int(args.C)
        if self.channel_dim <= 0:
            raise ValueError(f"--C must be a positive bottleneck dimension, got {self.channel_dim}")
        encoder_kwargs = dict(config.encoder_kwargs)
        model_name = 'SwinJSCC_w/o_SA' if args.model == 'SwinJSCC_w/o_SAandRA' else args.model
        if model_name not in ('SwinJSCC_w/o_SA', 'SwinJSCC_w/_SA'):
            raise ValueError(f"unsupported model {args.model!r}; supported models are the fixed-C baseline and SA")
        encoder_kwargs['model'] = model_name
        decoder_kwargs = dict(config.decoder_kwargs)
        decoder_kwargs['model'] = model_name
        self.encoder = create_encoder(**encoder_kwargs)
        self.decoder = create_decoder(**decoder_kwargs)
        if config.logger is not None:
            config.logger.info("Network config: ")
            config.logger.info("Encoder: ")
            config.logger.info(encoder_kwargs)
            config.logger.info("Decoder: ")
            config.logger.info(decoder_kwargs)
        self.distortion_loss = Distortion(args)
        self.channel = Channel(args, config)
        self.pass_channel = config.pass_channel
        self.squared_difference = torch.nn.MSELoss(reduction='none')
        self.H = self.W = 0
        self.multiple_snr = args.multiple_snr.split(",")
        for i in range(len(self.multiple_snr)):
            self.multiple_snr[i] = int(self.multiple_snr[i])
        self.downsample = config.downsample
        self.model = model_name
        self.widths = [float(width) for width in getattr(args, 'widths', '0.25,0.5,0.75,1.0').split(',')]
        if not self.widths or len(set(self.widths)) != len(self.widths):
            raise ValueError("--widths must contain unique width multipliers")
        for width in self.widths:
            if width not in (0.25, 0.5, 0.75, 1.0):
                raise ValueError(f"unsupported width {width}; choose from 0.25,0.5,0.75,1.0")
            encoder_dims = self.encoder.active_dims(width)
            decoder_dims = self.decoder.active_dims(width)
            encoder_heads = [layer.blocks[0].num_heads for layer in self.encoder.layers]
            decoder_heads = [layer.blocks[0].num_heads for layer in self.decoder.layers]
            for dim, heads in zip(encoder_dims + decoder_dims, encoder_heads + decoder_heads):
                if dim % heads != 0:
                    raise ValueError(
                        f"width {width} gives {dim} channels, not divisible by {heads} attention heads")
        width_pair_specification = getattr(args, 'width_pairs', None)
        self.width_pairs = self._parse_width_pairs(width_pair_specification)
        encoder_interface_dim = self.encoder.head_list.out_features
        decoder_interface_dim = self.decoder.head_list.in_features
        if encoder_interface_dim != decoder_interface_dim:
            raise ValueError("encoder and decoder channel-interface dimensions do not match")

    def _parse_width_pairs(self, specification):
        if specification is None or not specification.strip():
            return [(width, width) for width in self.widths]
        if specification.strip().lower() == 'all':
            return [(encoder_width, decoder_width)
                    for encoder_width in self.widths
                    for decoder_width in self.widths]

        pairs = []
        for item in specification.split(','):
            values = item.split(':')
            if len(values) != 2:
                raise ValueError(
                    "--width-pairs must be 'all' or comma-separated encoder:decoder pairs")
            pair = tuple(float(value) for value in values)
            if pair[0] not in self.widths or pair[1] not in self.widths:
                raise ValueError(
                    f"width pair {pair} contains a width not listed by --widths")
            if pair in pairs:
                raise ValueError(f"duplicate width pair {pair}")
            pairs.append(pair)
        return pairs

    def distortion_loss_wrapper(self, x_gen, x_real):
        distortion_loss = self.distortion_loss.forward(x_gen, x_real, normalization=self.config.norm)
        return distortion_loss

    def feature_pass_channel(self, feature, chan_param, avg_pwr=False,
                             shared_noise=None):
        noisy_feature = self.channel.forward(
            feature,
            chan_param,
            avg_pwr,
            shared_noise=shared_noise,
        )
        return noisy_feature

    def forward(self, input_image, given_SNR=None,
                given_width=1.0, given_decoder_width=None,
                shared_noise=None):
        encoder_width = check_width_ratio(given_width)
        decoder_width = encoder_width if given_decoder_width is None else check_width_ratio(given_decoder_width)
        for width in (encoder_width, decoder_width):
            if width not in self.widths:
                raise ValueError(f"width {width} was not configured by --widths")
        B, _, H, W = input_image.shape

        if H != self.H or W != self.W:
            self.encoder.update_resolution(H, W)
            self.decoder.update_resolution(H // (2 ** self.downsample), W // (2 ** self.downsample))
            self.H = H
            self.W = W

        if given_SNR is None:
            SNR = choice(self.multiple_snr)
            chan_param = SNR
        else:
            chan_param = given_SNR

        feature = self.encoder(input_image, chan_param, encoder_width)
        CBR = feature.numel() / 2 / input_image.numel()
        if self.pass_channel:
            noisy_feature = self.feature_pass_channel(
                feature,
                chan_param,
                shared_noise=shared_noise,
            )
        else:
            noisy_feature = feature

        recon_image = self.decoder(noisy_feature, chan_param, decoder_width)
        mse = self.squared_difference(input_image * 255., recon_image.clamp(0., 1.) * 255.)
        loss_G = self.distortion_loss.forward(input_image, recon_image.clamp(0., 1.))
        return recon_image, CBR, chan_param, mse.mean(), loss_G.mean()
