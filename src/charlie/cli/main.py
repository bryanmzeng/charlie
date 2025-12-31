"""Main CLI entry point."""

import typer
from rich.console import Console

from charlie.cli.commands import chat
from charlie.cli.commands import module

console = Console()

# Create main app
app = typer.Typer(
    name="charlie",
    help="Charlie - A modular RAG-based chat system",
    add_completion=False,
)

# Add subcommands
app.add_typer(module.app, name="module")
app.add_typer(chat.app, name="chat")


def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()

