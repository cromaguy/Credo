"""Command Line Interface for Credo."""

import sys

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from credo import __version__
from credo.banner import print_banner
from credo.orchestrator import CredoPipeline
from credo.schemas import CredibilityVerdict

console = Console()


@click.group(invoke_without_command=True)
@click.pass_context
def main(ctx: click.Context):
    """Credo: Multimodal Social Media Video Credibility Verification Platform."""
    if ctx.invoked_subcommand is None:
        print_banner()
        click.echo(ctx.get_help())


@main.command()
def version():
    """Display Credo version."""
    print_banner()


@main.command()
@click.argument("target", type=str)
@click.option("--output-dir", "-o", default="./reports", help="Directory to save audit reports.")
@click.option("--lake-dir", "-l", default=None, help="Custom Content Lake storage path.")
def analyze(target: str, output_dir: str, lake_dir: str):
    """Run multimodal forensics on a video URL or local file."""
    print_banner()
    console.print(
        Panel(f"Ingesting media: [bold cyan]{target}[/bold cyan]", title="Credo Forensic Pipeline")
    )

    try:
        pipeline = CredoPipeline(content_lake_dir=lake_dir, reports_dir=output_dir)
        card = pipeline.analyze(target)

        verdict_color = (
            "green"
            if card.verdict == CredibilityVerdict.CREDIBLE
            else ("yellow" if card.verdict == CredibilityVerdict.SUSPICIOUS else "red")
        )

        table = Table(title="Trust Score Card Summary", show_header=True)
        table.add_column("Metric", style="bold")
        table.add_column("Value", style=verdict_color)

        table.add_row("Video ID", card.video_id)
        table.add_row("Credibility Score", f"{card.credibility_score:.3f} / 1.000")
        table.add_row("Verdict", card.verdict.value)
        table.add_row("Confidence Level", f"{card.confidence_level * 100:.1f}%")
        table.add_row("Evidence Items", str(len(card.evidence_trail)))

        console.print(table)
        console.print(
            f"\n[green]Audit report saved to directory:[/green] [underline]{output_dir}[/underline]"
        )
    except Exception as e:
        console.print(f"[bold red]Analysis failed:[/bold red] {e}")
        sys.exit(1)


@main.group()
def dataset():
    """Dataset generation and manipulation tools."""
    pass


@dataset.command(name="build")
@click.option(
    "--links-file",
    "-f",
    type=click.Path(exists=True),
    help="Path to text or CSV file with social URLs.",
)
@click.option("--url", "-u", type=str, help="Single social media URL to process.")
@click.option(
    "--output-dir", "-o", default="./data", help="Output directory for generated datasets."
)
@click.option(
    "--label", "-l", type=click.Choice(["0", "1"]), help="Ground-truth label (0=Real, 1=Fake)."
)
def dataset_build(links_file: str, url: str, output_dir: str, label: str):
    """Convert social media links into formatted training datasets."""
    from pathlib import Path

    from credo.banner import print_banner
    from scripts.generate_dataset_from_links import DatasetGenerator

    print_banner()

    console.print(
        Panel(
            f"Building training datasets in: [bold cyan]{output_dir}[/bold cyan]",
            title="Credo Dataset Builder",
        )
    )
    generator = DatasetGenerator(output_root=Path(output_dir))

    if links_file:
        res_list = generator.build_from_links_file(Path(links_file))
        console.print(
            f"[green]Successfully processed {len(res_list)} URLs into training datasets.[/green]"
        )
    elif url:
        lbl = int(label) if label is not None else None
        res_item = generator.process_url(url, ground_truth_label=lbl)
        console.print(f"[green]Successfully processed URL. Video ID: {res_item['video_id']}[/green]")
    else:
        console.print("[yellow]Please specify --links-file or --url.[/yellow]")


if __name__ == "__main__":
    main()
