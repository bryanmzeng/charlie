"""Chat management CLI commands."""

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from charlie.chat.chat import ChatManager
from charlie.chat.history import ChatHistoryStorage
from charlie.core.config import AppConfig
from charlie.modules.registry import ModuleRegistry
from charlie.providers.embeddings.factory import create_embedding_provider
from charlie.providers.llm.factory import create_llm_provider
from charlie.providers.vector_store.factory import create_vector_store
from charlie.retrieval.retriever import SimpleRetriever

console = Console()
app = typer.Typer(name="chat", help="Manage and run chats")


def get_chat_manager(module_name: str) -> ChatManager:
    """Get chat manager for a module."""
    config = AppConfig()
    registry = ModuleRegistry(config)
    module = registry.get_module(module_name)

    if not module:
        raise ValueError(f"Module '{module_name}' not found")

    # Create providers
    llm_provider = create_llm_provider(config.llm)
    embedding_provider = create_embedding_provider(config.embedding)
    vector_store = create_vector_store(
        config.vector_store,
        persist_directory=module.vector_store_directory,
        collection_name=f"{module_name}_docs",
    )

    # Create retriever
    retriever = SimpleRetriever(vector_store, embedding_provider)

    # Create history storage
    history_storage = ChatHistoryStorage(module.chats_path)

    # Create chat manager
    return ChatManager(
        module_name=module_name,
        llm_provider=llm_provider,
        retriever=retriever,
        history_storage=history_storage,
    )


@app.command()
def create(
    module: str = typer.Argument(..., help="Module name"),
):
    """Create a new chat session."""
    try:
        chat_manager = get_chat_manager(module)
        chat = chat_manager.create_chat()
        console.print(f"[green]✓[/green] Created chat session")
        console.print(f"  Chat ID: {chat.chat_id}")
        console.print(f"  Module: {module}")
        console.print(f"\nUse 'chat run {module} {chat.chat_id}' to start chatting")
    except ValueError as e:
        console.print(f"[red]✗[/red] Error: {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]✗[/red] Unexpected error: {e}")
        raise typer.Exit(1)


@app.command()
def list(
    module: str = typer.Argument(..., help="Module name"),
):
    """List all chats for a module."""
    try:
        chat_manager = get_chat_manager(module)
        chats = chat_manager.history_storage.list_chats(module_name=module)

        if not chats:
            console.print(f"[yellow]No chats found for module '{module}'[/yellow]")
            return

        from rich.table import Table

        table = Table(title=f"Chats for module '{module}'")
        table.add_column("Chat ID", style="cyan")
        table.add_column("Created", style="green")
        table.add_column("Updated", style="green")
        table.add_column("Messages", style="yellow")

        for chat in chats:
            table.add_row(
                chat.chat_id[:8] + "...",
                chat.created_at[:10],
                chat.updated_at[:10],
                str(len(chat.messages)),
            )

        console.print(table)
    except ValueError as e:
        console.print(f"[red]✗[/red] Error: {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]✗[/red] Unexpected error: {e}")
        raise typer.Exit(1)


@app.command()
def run(
    module: str = typer.Argument(..., help="Module name"),
    chat_id: str = typer.Argument(None, help="Chat ID (creates new if not provided)"),
):
    """Run an interactive chat session."""
    try:
        chat_manager = get_chat_manager(module)

        # Get or create chat
        if chat_id:
            chat = chat_manager.get_chat(chat_id)
            if not chat:
                console.print(f"[red]✗[/red] Chat '{chat_id}' not found")
                raise typer.Exit(1)
        else:
            chat = chat_manager.create_chat()
            console.print(f"[green]✓[/green] Created new chat session: {chat.chat_id}")

        console.print(f"\n[bold]Chatting with module '{module}'[/bold]")
        console.print("Type 'exit' or 'quit' to end the chat\n")

        # Interactive loop
        while True:
            try:
                user_input = typer.prompt("You")
                if user_input.lower() in ["exit", "quit"]:
                    break

                if not user_input.strip():
                    continue

                console.print("[yellow]Thinking...[/yellow]")
                response = chat_manager.send_message(chat.chat_id, user_input)

                console.print("\n[bold]Assistant:[/bold]")
                console.print(Panel(Markdown(response), border_style="blue"))
                console.print()

            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted. Use 'exit' to quit.[/yellow]")
            except EOFError:
                break

        console.print(f"\n[green]Chat session ended. Chat ID: {chat.chat_id}[/green]")

    except ValueError as e:
        console.print(f"[red]✗[/red] Error: {e}")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]✗[/red] Unexpected error: {e}")
        import traceback

        traceback.print_exc()
        raise typer.Exit(1)

