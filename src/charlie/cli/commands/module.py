"""Module management CLI commands."""

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from charlie.core.config import AppConfig
from charlie.modules.registry import ModuleRegistry

console = Console()
app = typer.Typer(name="module", help="Manage modules")


def get_registry() -> ModuleRegistry:
    """Get module registry instance."""
    config = AppConfig()
    return ModuleRegistry(config)


@app.command()
def create(
    name: str = typer.Argument(..., help="Module name"),
    knowledge_path: str = typer.Argument(..., help="Path to knowledge directory"),
    description: str = typer.Option("", "--description", "-d", help="Module description"),
):
    """Create a new module."""
    registry = get_registry()

    try:
        module = registry.create_module(
            name=name,
            knowledge_path=Path(knowledge_path),
            description=description if description else None,
        )
        console.print(f"[green]✓[/green] Created module '{name}'")
        console.print(f"  Root: {module.root_path}")
        console.print(f"  Knowledge: {module.knowledge_directory}")
    except ValueError as e:
        console.print(f"[red]✗[/red] Error: {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]✗[/red] Unexpected error: {e}")
        raise typer.Exit(1)


@app.command()
def list():
    """List all modules."""
    registry = get_registry()
    modules = registry.list_modules()

    if not modules:
        console.print("[yellow]No modules found[/yellow]")
        return

    table = Table(title="Modules")
    table.add_column("Name", style="cyan")
    table.add_column("Description", style="magenta")
    table.add_column("Knowledge Path", style="green")

    for module in modules:
        table.add_row(
            module.name,
            module.config.description or "",
            str(module.knowledge_directory),
        )

    console.print(table)


@app.command()
def delete(
    name: str = typer.Argument(..., help="Module name"),
    force: bool = typer.Option(False, "--force", "-f", help="Force deletion without confirmation"),
):
    """Delete a module."""
    registry = get_registry()

    if not registry.module_exists(name):
        console.print(f"[red]✗[/red] Module '{name}' not found")
        raise typer.Exit(1)

    if not force:
        confirm = typer.confirm(f"Delete module '{name}' and all its data?")
        if not confirm:
            console.print("Cancelled")
            return

    if registry.delete_module(name):
        console.print(f"[green]✓[/green] Deleted module '{name}'")
    else:
        console.print(f"[red]✗[/red] Failed to delete module '{name}'")
        raise typer.Exit(1)


@app.command()
def info(name: str = typer.Argument(..., help="Module name")):
    """Show module information."""
    registry = get_registry()
    module = registry.get_module(name)

    if not module:
        console.print(f"[red]✗[/red] Module '{name}' not found")
        raise typer.Exit(1)

    console.print(f"\n[bold]Module: {module.name}[/bold]")
    console.print(f"  Description: {module.config.description or '(none)'}")
    console.print(f"  Root Path: {module.root_path}")
    console.print(f"  Knowledge Path: {module.knowledge_directory}")
    console.print(f"  Vector Store: {module.vector_store_directory}")
    console.print(f"  Chats: {module.chats_path}")


@app.command()
def ingest(
    name: str = typer.Argument(..., help="Module name"),
    rebuild: bool = typer.Option(False, "--rebuild", "-r", help="Rebuild index from scratch"),
):
    """Ingest documents into a module's vector store."""
    from charlie.ingestion.pipeline import SimpleIngestionPipeline
    from charlie.providers.embeddings.factory import create_embedding_provider
    from charlie.providers.vector_store.factory import create_vector_store

    config = AppConfig()
    registry = get_registry()
    module = registry.get_module(name)

    if not module:
        console.print(f"[red]✗[/red] Module '{name}' not found")
        raise typer.Exit(1)

    console.print(f"[yellow]Ingesting documents for module '{name}'...[/yellow]")

    try:
        # Create providers
        embedding_provider = create_embedding_provider(config.embedding)
        vector_store = create_vector_store(
            config.vector_store,
            persist_directory=module.vector_store_directory,
            collection_name=f"{name}_docs",
        )

        # Rebuild if requested
        if rebuild:
            console.print("[yellow]Rebuilding index...[/yellow]")
            vector_store.delete_all()

        # Create ingestion pipeline
        pipeline = SimpleIngestionPipeline()

        # Ingest directory
        stats = pipeline.ingest_directory(
            directory_path=str(module.knowledge_directory),
            vector_store=vector_store,
            embedding_provider=embedding_provider,
        )

        # Update index state
        index_state = module.get_index_state()
        # For MVP, we'll just track that ingestion happened
        index_state["last_ingestion"] = "completed"
        module.update_index_state(index_state)

        console.print(f"[green]✓[/green] Ingestion complete!")
        console.print(f"  Files ingested: {stats['ingested']}")
        console.print(f"  Files failed: {stats['failed']}")
        console.print(f"  Total files: {stats['total_files']}")

        if stats["failed"] > 0:
            console.print(f"\n[yellow]Failed files:[/yellow]")
            for file_path, error in stats["failed_files"][:10]:  # Show first 10
                console.print(f"  {file_path}: {error}")

    except Exception as e:
        console.print(f"[red]✗[/red] Error during ingestion: {e}")
        raise typer.Exit(1)

