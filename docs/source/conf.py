"""Sphinx settings for the checked-out X-ANFIS version."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from xanfis import __version__  # noqa: E402

project = "X-ANFIS"
copyright = "2025–2026, Thieu"
author = "Thieu"
release = __version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
html_theme = "sphinx_rtd_theme"
autodoc_member_order = "bysource"
autodoc_default_options = {
    "exclude-members": "SUPPORTED_OPTIMIZERS,set_fit_request,set_partial_fit_request,set_score_request",
}
