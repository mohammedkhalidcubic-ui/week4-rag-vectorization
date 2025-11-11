import typer
from rich import print
from index.embed import build_embeddings, EmbeddingConfig

def main(from_: str = typer.Option(..., "--from", help="Path to processed data folder")):
    """Build embeddings from processed data."""
    cfg = EmbeddingConfig(input_dir=from_)
    print(f"[bold cyan]Starting embedding build for:[/bold cyan] {from_}")
    build_embeddings(cfg)

if __name__ == "__main__":
    typer.run(main)
