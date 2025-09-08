from pathlib import Path

import typer
from dotenv import load_dotenv

from huggingface_hub import HfApi

app = typer.Typer(
    add_completion=False, no_args_is_help=True, pretty_exceptions_show_locals=False
)

load_dotenv()


@app.command()
def upload(
    folder_dir: Path = typer.Option(
        "decoder-model",
        exists=True,
        file_okay=False,
        readable=True,
        help="Directory to push",
    ),
    repo_id: str = typer.Option(
        "Luke100000/dc-ae-mini-f32c32-sana-1.1-diffusers",
        help="Path to save on Hugging Face",
    ),
):
    api = HfApi()

    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        exist_ok=True,
    )

    api.upload_folder(
        folder_path=folder_dir,
        repo_id=repo_id,
        repo_type="model",
    )


if __name__ == "__main__":
    app()
