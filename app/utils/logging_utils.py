from rich.console import Console
from rich.markdown import Markdown

console = Console()

def info(msg: str):
    console.print(f"[bold blue]INFO:[/bold blue] {msg}")

def warn(msg: str):
    console.print(f"[bold yellow]WARN:[/bold yellow] {msg}")

def err(msg: str):
    console.print(f"[bold red]ERROR:[/bold red] {msg}")

def md(text: str):
    console.print(Markdown(text))
