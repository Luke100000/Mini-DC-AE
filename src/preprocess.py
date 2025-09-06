from pathlib import Path

import numpy as np
import torch
import typer

from diffusers import AutoencoderDC
from tqdm.auto import tqdm
from torch.utils.data import Dataset, DataLoader

from src.utils import list_images, load_and_preprocess


def encode_batch(vae: AutoencoderDC, batch: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        out = vae.encode(batch)
        return out.latent.detach().to(torch.float32).cpu().numpy()


def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


class ImageDataset(Dataset):
    def __init__(self, root: Path, size: int = 256):
        self.paths = list_images(root)
        self.root = root
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        image = load_and_preprocess(path, size=self.size)
        return idx, image


app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def build_latents(
    images_dir: Path = typer.Option(
        "imagenet",
        exists=True,
        file_okay=False,
        readable=True,
        help="Nested image dataset root",
    ),
    latents_dir: Path = typer.Option(
        "imagenet_latents",
        file_okay=False,
        help="Output directory for latent dataset (.npz per image)",
    ),
    model_id: str = typer.Option(
        "mit-han-lab/dc-ae-lite-f32c32-sana-1.1-diffusers",
        help="Hugging Face model id for AutoencoderDC",
    ),
    device: str = typer.Option(
        "cuda" if torch.cuda.is_available() else "cpu", help="torch device"
    ),
    dtype: str = typer.Option("bfloat16", help="torch dtype", show_default=True),
    batch_size: int = typer.Option(16, min=1),
    image_size: int = typer.Option(256, help="Final square size for preprocessing"),
):
    device = torch.device(device)
    dtype = getattr(torch, dtype)

    # Load model
    ae = AutoencoderDC.from_pretrained(model_id)
    del ae.decoder
    ae = ae.to(device=device, dtype=dtype)
    ae.eval()

    # Load data
    dataset = ImageDataset(images_dir, size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=8, pin_memory=True)

    for indices, images in tqdm(loader, total=len(loader)):
        batch = images.to(device=device, dtype=dtype)
        latents = encode_batch(ae, batch)

        for i, index in enumerate(indices):
            path = dataset.paths[index]
            rel = path.relative_to(images_dir)
            latent_path = (latents_dir / rel).with_suffix(".npz")

            latent_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(latent_path, latent=latents[i])


if __name__ == "__main__":
    app()
