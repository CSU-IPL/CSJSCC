import torch.nn as nn
import numpy as np
import os
import torch
import time


class Channel(nn.Module):
    """
    Currently the channel model is either error free, erasure channel,
    rayleigh channel or the AWGN channel.
    """

    def __init__(self, args, config):
        super(Channel, self).__init__()
        self.config = config
        self.chan_type = args.channel_type
        self.device = config.device
        self.h = torch.sqrt(torch.randn(1) ** 2
                            + torch.randn(1) ** 2) / 1.414
        if config.logger:
            config.logger.info('【Channel】: Built {} channel, SNR {} dB.'.format(
                args.channel_type, args.multiple_snr))

    def gaussian_noise_layer(self, input_layer, std, name=None):
        device = input_layer.device
        noise_real = torch.normal(mean=0.0, std=std, size=np.shape(input_layer), device=device)
        noise_imag = torch.normal(mean=0.0, std=std, size=np.shape(input_layer), device=device)
        noise = noise_real + 1j * noise_imag
        return input_layer + noise

    def rayleigh_noise_layer(self, input_layer, std, name=None):
        device = input_layer.device
        noise_real = torch.normal(mean=0.0, std=std, size=np.shape(input_layer), device=device)
        noise_imag = torch.normal(mean=0.0, std=std, size=np.shape(input_layer), device=device)
        noise = noise_real + 1j * noise_imag
        h = torch.sqrt(torch.normal(mean=0.0, std=1, size=np.shape(input_layer), device=device) ** 2
                       + torch.normal(mean=0.0, std=1, size=np.shape(input_layer), device=device) ** 2) / np.sqrt(2)
        return input_layer * h + noise


    def complex_normalize(self, x, power):
        pwr = torch.mean(x ** 2) * 2
        out = np.sqrt(power) * x / torch.sqrt(pwr)
        return out, pwr


    def forward(self, input, chan_param, avg_pwr=False, shared_noise=None):
        if avg_pwr:
            power = 1
            channel_tx = np.sqrt(power) * input / torch.sqrt(avg_pwr * 2)
        else:
            channel_tx, pwr = self.complex_normalize(input, power=1)
        input_shape = channel_tx.shape
        channel_in = channel_tx.reshape(-1)
        L = channel_in.shape[0]
        channel_in = channel_in[:L // 2] + channel_in[L // 2:] * 1j
        channel_output = self.complex_forward(
            channel_in,
            chan_param,
            shared_noise=shared_noise,
        )
        channel_output = torch.cat([torch.real(channel_output), torch.imag(channel_output)])
        channel_output = channel_output.reshape(input_shape)
        if self.chan_type == 1 or self.chan_type == 'awgn':
            noise = (channel_output - channel_tx).detach()
            noise.requires_grad = False
            channel_tx = channel_tx + noise
            if avg_pwr:
                return channel_tx * torch.sqrt(avg_pwr * 2)
            else:
                return channel_tx * torch.sqrt(pwr)
        elif self.chan_type == 2 or self.chan_type == 'rayleigh':
            if avg_pwr:
                return channel_output * torch.sqrt(avg_pwr * 2)
            else:
                return channel_output * torch.sqrt(pwr)

    def _shared_noise_for(self, channel_in, chan_param, shared_noise):
        """Create or validate one channel realization for a training batch.

        The shared dictionary is created by the training loop once per batch.
        It stores standard-normal samples, so each width can apply its own
        power normalization while reusing the same underlying realization.
        """
        if shared_noise is None:
            return None

        if not isinstance(shared_noise, dict):
            raise TypeError("shared_noise must be a dictionary or None")

        shape = tuple(channel_in.shape)
        device = channel_in.device
        dtype = channel_in.real.dtype
        channel_type = self.chan_type

        if "shape" in shared_noise:
            if shared_noise["shape"] != shape:
                raise ValueError(
                    "shared channel noise was created for a different feature shape")
            if shared_noise["device"] != str(device) or shared_noise["dtype"] != dtype:
                raise ValueError(
                    "shared channel noise must stay on the same device and dtype within a batch")
            if shared_noise["channel_type"] != channel_type:
                raise ValueError(
                    "shared channel noise cannot mix channel types within a batch")
            if shared_noise["chan_param"] != float(chan_param):
                raise ValueError(
                    "shared channel noise cannot mix SNR values within a batch")
            return shared_noise

        shared_noise["shape"] = shape
        shared_noise["device"] = str(device)
        shared_noise["dtype"] = dtype
        shared_noise["channel_type"] = channel_type
        shared_noise["chan_param"] = float(chan_param)
        shared_noise["noise_real"] = torch.randn_like(channel_in.real)
        shared_noise["noise_imag"] = torch.randn_like(channel_in.real)
        if channel_type == 2 or channel_type == "rayleigh":
            fading_real = torch.randn_like(channel_in.real)
            fading_imag = torch.randn_like(channel_in.real)
            shared_noise["fading"] = torch.sqrt(
                fading_real ** 2 + fading_imag ** 2
            ) / np.sqrt(2)
        return shared_noise

    def complex_forward(self, channel_in, chan_param, shared_noise=None):
        if self.chan_type == 0 or self.chan_type == 'none':
            return channel_in

        elif self.chan_type == 1 or self.chan_type == 'awgn':
            channel_tx = channel_in
            sigma = np.sqrt(1.0 / (2 * 10 ** (chan_param / 10)))
            if shared_noise is not None:
                shared_noise = self._shared_noise_for(
                    channel_in, chan_param, shared_noise)
                noise = sigma * (
                    shared_noise["noise_real"] + 1j * shared_noise["noise_imag"])
                return channel_tx + noise
            chan_output = self.gaussian_noise_layer(channel_tx,
                                                    std=sigma,
                                                    name="awgn_chan_noise")
            return chan_output

        elif self.chan_type == 2 or self.chan_type == 'rayleigh':
            channel_tx = channel_in
            sigma = np.sqrt(1.0 / (2 * 10 ** (chan_param / 10)))
            if shared_noise is not None:
                shared_noise = self._shared_noise_for(
                    channel_in, chan_param, shared_noise)
                noise = sigma * (
                    shared_noise["noise_real"] + 1j * shared_noise["noise_imag"])
                return channel_tx * shared_noise["fading"] + noise
            chan_output = self.rayleigh_noise_layer(channel_tx,
                                                    std=sigma,
                                                    name="rayleigh_chan_noise")
            return chan_output


    def noiseless_forward(self, channel_in):
        channel_tx = self.normalize(channel_in, power=1)
        return channel_tx

