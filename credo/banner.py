"""ASCII Art Banner and Version Display for Credo CLI and interactive scripts."""

from credo import __version__

BANNER_ART = """
 ██████╗██████╗ ███████╗██████╗  ██████╗
██╔════╝██╔══██╗██╔════╝██╔══██╗██╔═══██╗
██║     ██████╔╝█████╗  ██║  ██║██║   ██║
██║     ██╔══██╗██╔══╝  ██║  ██║██║   ██║
╚██████╗██║  ██║███████╗██████╔╝╚██████╔╝
 ╚═════╝╚═╝  ╚═╝╚══════╝╚═════╝  ╚═════╝"""


def get_banner(version: str | None = None) -> str:
    """Returns the ASCII banner formatted with the real version."""
    ver = version or __version__
    padding = " " * 6
    return f"{BANNER_ART}\n\n{padding}Credo Platform v{ver}\n"


def print_banner(version: str | None = None) -> None:
    """Prints the ASCII banner followed by the real version."""
    try:
        print(get_banner(version=version))
    except (UnicodeEncodeError, Exception):
        ver = version or __version__
        print(f"=== Credo Platform v{ver} ===")
