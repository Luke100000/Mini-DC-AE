import os
from pathlib import Path
from typing import Optional

from torchmetrics.image.fid import FrechetInceptionDistance
import torch
import typer
from PIL import Image
from diffusers.models.autoencoders.autoencoder_dc import Decoder, AutoencoderDC
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import (
    Dataset,
    random_split,
    DataLoader,
)
import numpy as np
import pytorch_lightning as pl

from src.modules.losses import GeneralLPIPSWithDiscriminator
from src.utils import load_and_preprocess, list_images


class LatentImageDataset(Dataset):
    def __init__(self, image_root: Path, latent_root: Path, image_size: int):
        self.image_paths = []
        self.latent_paths = []
        for path in list_images(image_root):
            rel = path.relative_to(image_root)
            latent_path = (latent_root / rel).with_suffix(".npz")
            if latent_path.exists():
                self.image_paths.append(path)
                self.latent_paths.append(latent_path)

        self.image_size = image_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        latent = np.load(self.latent_paths[idx])["latent"]
        latent = torch.from_numpy(latent).float()
        image = load_and_preprocess(self.image_paths[idx], self.image_size)
        return latent, image


def get_ae():
    # The default AutoencoderDC used in Sana but with a smaller decoder
    # https://huggingface.co/mit-han-lab/dc-ae-lite-f32c32-sana-1.1-diffusers
    # The encoder is stripped and not uploaded,
    # but to infer the teacher model the config is kept
    return AutoencoderDC(
        in_channels=3,
        latent_channels=32,
        attention_head_dim=32,
        encoder_block_types=(
            "ResBlock",
            "ResBlock",
            "ResBlock",
            "EfficientViTBlock",
            "EfficientViTBlock",
            "EfficientViTBlock",
        ),
        decoder_block_types="ResBlock",
        encoder_block_out_channels=(128, 256, 512, 512, 1024, 1024),
        decoder_block_out_channels=(32, 64, 128, 128, 256, 256),
        encoder_layers_per_block=(2, 2, 2, 3, 3, 3),
        decoder_layers_per_block=(0, 2, 4, 3, 3, 3),
        encoder_qkv_multiscales=((), (), (), (5,), (5,), (5,)),
        decoder_qkv_multiscales=((), (), (), (), (), ()),
        upsample_block_type="pixel_shuffle",
        downsample_block_type="Conv",
        decoder_norm_types="rms_norm",
        decoder_act_fns="silu",
        encoder_out_shortcut=True,
        decoder_in_shortcut=True,
        decoder_conv_act_fn="silu",
        scaling_factor=0.41407,
    )


class DecoderTrainer(pl.LightningModule):
    def __init__(
        self,
        decoder: Decoder,
        save_dir: str = "outputs",
        save_freq: int = 4,
        refinement_phase: bool = False,
    ):
        super().__init__()

        self.decoder = decoder
        self.refinement_phase = refinement_phase

        self.criterion = GeneralLPIPSWithDiscriminator(
            perceptual_weight=0.25,
            disc_start=10000,
            disc_weight=0.25 if refinement_phase else 0,
        )

        self.save_dir = save_dir
        self.save_freq = save_freq
        os.makedirs(save_dir, exist_ok=True)

        self.automatic_optimization = False

        self.fid = FrechetInceptionDistance(normalize=True)

    def forward(self, latent):
        return self.decoder(latent)

    def common_step(self, batch, split: str):
        latent, image = batch
        reconstructions = self(latent)

        g_loss, d_loss, metrics = self.criterion(
            inputs=image,
            reconstructions=reconstructions,
            global_step=self.global_step,
        )

        self.log(f"{split}_generator_loss", g_loss, prog_bar=True)
        self.log(f"{split}_discriminator_loss", d_loss, prog_bar=True)

        for k, v in metrics.items():
            self.log(f"{split}_{k}", v, prog_bar=False)

        return g_loss, d_loss, reconstructions

    def training_step(self, batch, batch_idx):
        g_opt, d_opt = self.optimizers()

        g_loss, d_loss, reconstructions = self.common_step(batch, split="train")

        # Generator
        g_opt.zero_grad()
        self.manual_backward(g_loss)
        g_opt.step()

        # Discriminator
        if self.refinement_phase:
            d_opt.zero_grad()
            self.manual_backward(d_loss)
            d_opt.step()

    def validation_step(self, batch, batch_idx):
        latent, image = batch
        _, _, reconstruction = self.common_step(batch, split="val")

        self.fid.update(image, real=True)
        self.fid.update(reconstruction, real=False)

        if batch_idx % self.save_freq == 0:
            img_pair = torch.cat([image[0], reconstruction[0]], dim=-1)
            img_pair = img_pair.permute(1, 2, 0)
            img_pair = (img_pair.detach().cpu() * 0.5 + 0.5).clamp(0, 1)
            save_path = os.path.join(
                self.save_dir,
                f"epoch{self.current_epoch}_batch{batch_idx}.png",
            )
            img_pair = (np.asarray(img_pair) * 255).round().astype("uint8")
            Image.fromarray(img_pair).save(save_path)

    def on_validation_epoch_end(self):
        fid_score = self.fid.compute()
        self.log("val_fid", fid_score, prog_bar=True)
        self.fid.reset()

    def configure_optimizers(self):
        opt_decoder = torch.optim.AdamW(
            self.decoder.parameters(),
            lr=6.4e-5 if self.refinement_phase else 5.4e-5,
            betas=(0.5, 0.9) if self.refinement_phase else (0.9, 0.999),
            weight_decay=0.1,
        )
        opt_discriminator = torch.optim.AdamW(
            self.criterion.get_trainable_parameters(),
            lr=1e-4,
            betas=(0.9, 0.999),
            weight_decay=1e-2,
        )
        return [opt_decoder, opt_discriminator]


app = typer.Typer(
    add_completion=False, no_args_is_help=True, pretty_exceptions_show_locals=False
)


@app.command()
def train(
    images_dir: Path = typer.Option(
        ...,
        exists=True,
        file_okay=False,
        readable=True,
        help="Nested image dataset root",
    ),
    latents_dir: Path = typer.Option(
        ...,
        file_okay=False,
        help="Directory for latent dataset",
    ),
    precision: str = typer.Option(
        "bf16-mixed", help="Training precision", show_default=True
    ),
    checkpoint_path: Optional[Path] = typer.Option(
        None,
        exists=True,
        file_okay=True,
        readable=True,
        help="Path to a checkpoint to resume training from",
    ),
    batch_size: int = typer.Option(16, min=1),
    image_size: int = typer.Option(256, help="Image size"),
    epochs: int = typer.Option(100, help="Training epochs"),
    refinement_phase: bool = typer.Option(False, help="Use refinement phase with GAN"),
):
    # Load data
    dataset = LatentImageDataset(images_dir, latents_dir, image_size=image_size)
    val_size = min(256, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, num_workers=4, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, num_workers=4, shuffle=False
    )

    # Create decoder only
    decoder = get_ae().decoder

    if refinement_phase:
        # freeze everything
        for param in decoder.parameters():
            param.requires_grad = False

        # unfreeze the last block
        for param in decoder.up_blocks[-1].parameters():
            param.requires_grad = True

    if checkpoint_path is not None:
        # Continue from a checkpoint
        model = DecoderTrainer.load_from_checkpoint(
            checkpoint_path,
            strict=False,
            decoder=decoder,
            refinement_phase=refinement_phase,
        )
    else:
        # Wrap into LightningModule for training
        model = DecoderTrainer(decoder, refinement_phase=refinement_phase)

    # Save the best model
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints",
        filename="best-model",
        monitor="val_generator_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )

    # Train
    trainer = pl.Trainer(
        max_epochs=epochs,
        strategy=DDPStrategy(find_unused_parameters=True),
        accelerator="gpu",
        devices=-1,
        num_sanity_val_steps=0,
        precision=precision,
        callbacks=[checkpoint_callback],
        logger=TensorBoardLogger("."),
        limit_train_batches=(16 * 1024) // batch_size,
        limit_val_batches=256 // batch_size,
    )
    if epochs > 0:
        trainer.fit(model, train_loader, val_loader)

    # Save the final model
    ae = get_ae()
    ae.encoder = None
    ae.decoder = DecoderTrainer.load_from_checkpoint(
        "checkpoints/last.ckpt" if epochs > 0 else checkpoint_path,
        decoder=ae.decoder,
        strict=False,
    ).decoder
    ae.save_pretrained("decoder-model")


if __name__ == "__main__":
    app()
