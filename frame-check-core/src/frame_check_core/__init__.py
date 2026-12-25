"""
frame-check: A static column checker for dataframes!
"""

from .checker import Checker
from .cli import create_parser, main
from .config import Config

__all__ = ["Checker", "Config", "create_parser", "main"]
