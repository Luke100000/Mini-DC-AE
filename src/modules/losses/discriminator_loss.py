from typing import Iterator, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..lpips.loss.lpips import LPIPS
from ..lpips.model.model import weights_init, NLayerDiscriminator


def hinge_d_loss(logits_real, logits_fake):
    loss_real = torch.mean(F.relu(1.0 - logits_real))
    loss_fake = torch.mean(F.relu(1.0 + logits_fake))
    d_loss = 0.5 * (loss_real + loss_fake)
    return d_loss


class GeneralLPIPSWithDiscriminator(nn.Module):
    def __init__(
        self,
        disc_start: int,
        disc_num_layers: int = 3,
        disc_in_channels: int = 3,
        disc_weight: float = 1.0,
        perceptual_weight: float = 1.0,
        pixel_loss: str = "l1",
    ):
        super().__init__()

        assert pixel_loss in ["l1", "l2"]

        self.pixel_loss = (
            lambda x, y: torch.abs(x - y) if pixel_loss == "l1" else torch.pow(x - y, 2)
        )

        self.perceptual_loss = LPIPS().eval()
        self.perceptual_weight = perceptual_weight

        self.discriminator = NLayerDiscriminator(
            input_nc=disc_in_channels,
            n_layers=disc_num_layers,
            use_actnorm=False,
        ).apply(weights_init)

        self.discriminator_iter_start = disc_start
        self.disc_loss = hinge_d_loss
        self.disc_weight = disc_weight

    def get_trainable_parameters(self) -> Iterator[nn.Parameter]:
        return self.discriminator.parameters()

    def forward(
        self, inputs: torch.Tensor, reconstructions: torch.Tensor, global_step: int
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        # Reconstruction loss
        rec_loss = self.pixel_loss(inputs.contiguous(), reconstructions.contiguous())

        # Perceptual loss
        if self.perceptual_weight > 0:
            p_loss = self.perceptual_loss(
                inputs.contiguous(), reconstructions.contiguous()
            )
        else:
            p_loss = torch.tensor(0.0, requires_grad=True)

        # Generator adversarial loss
        if self.disc_weight > 0:
            logits_discriminator = self.discriminator(reconstructions.contiguous())
            d_weight = min(1.0, global_step / self.discriminator_iter_start)
            g_adv_loss = -torch.mean(logits_discriminator) * d_weight
        else:
            g_adv_loss = torch.tensor(0.0, requires_grad=True)
            d_weight = 0.0

        rec_loss = torch.mean(rec_loss)
        p_loss = torch.mean(p_loss)
        g_loss = (
            rec_loss + p_loss * self.perceptual_weight + g_adv_loss * self.disc_weight
        )

        # Discriminator loss
        if self.disc_weight == 0:
            logits_real = self.discriminator(inputs.contiguous().detach())
            logits_fake = self.discriminator(reconstructions.contiguous().detach())
            d_loss = self.disc_loss(logits_real, logits_fake) * d_weight
        else:
            d_loss = torch.tensor(0.0, requires_grad=True)

        # Logging
        log = {
            "loss/reconstruction": rec_loss.detach(),
            "loss/perceptual": p_loss.detach(),
            "loss/adversarial": g_adv_loss.detach(),
            "loss/adversarial_weight": d_weight,
        }

        return g_loss, d_loss, log
