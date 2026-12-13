"""Sphinx configuration of the tcdtree documentation."""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.abspath("../src"))

import tcdtree  # noqa: E402

project = "tcdtree"
author = "László Gadár, János Abonyi"
copyright = f"{date.today().year}, {author}"
release = tcdtree.__version__
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
    "sphinx_copybutton",
    "sphinx_design",
    "myst_parser",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

autosummary_generate = True
autodoc_default_options = {"members": True, "inherited-members": False, "show-inheritance": True}
autodoc_typehints = "none"
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
numpydoc_xref_param_type = False
numpydoc_validation_checks = set()

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "within_subsection_order": "FileNameSortKey",
    "download_all_examples": True,
    "remove_config_comments": True,
    "image_scrapers": ("matplotlib",),
    "capture_repr": ("_repr_html_", "__repr__"),
    "reference_url": {"tcdtree": None},
    "backreferences_dir": os.path.join("api", "generated"),
    "doc_module": ("tcdtree",),
    "inspect_global_variables": False,
    "binder": {
        "org": "ComplexSystemsIntelligence",
        "repo": "tcdtree",
        "branch": "main",
        "binderhub_url": "https://mybinder.org",
        "dependencies": "../binder/requirements.txt",
        "notebooks_dir": "notebooks",
        "use_jupyter_lab": True,
    },
    "first_notebook_cell": "%pip install -q tcdtree",
    "default_thumb_file": os.path.join(os.path.dirname(__file__), "_static", "logo.png"),
}
from sphinx_gallery.sorting import ExplicitOrder  # noqa: E402

sphinx_gallery_conf["subsection_order"] = ExplicitOrder(
    ["../examples/01_basics", "../examples/02_protocol", "../examples/03_paths", "../examples/04_hazard",
     "../examples/05_applications"])

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["new-tab.js"]
html_logo = "_static/logo.png"
html_favicon = "_static/favicon.png"
html_title = "tcdtree"
html_theme_options = {
    "github_url": "https://github.com/ComplexSystemsIntelligence/tcdtree",
    "logo": {"text": "tcdtree"},
    "external_links": [
        {"name": "Complex Systems Intelligence", "url": "https://complexsystemsintelligence.github.io/"},
    ],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc", "sourcelink"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}
html_context = {"github_user": "ComplexSystemsIntelligence", "github_repo": "tcdtree", "github_version": "main",
                "doc_path": "docs"}

# GoatCounter page-view counter (added by add_goatcounter.py)
html_js_files = list(globals().get("html_js_files", [])) + [
    ("https://gc.zgo.at/count.js", {"async": "async", "data-goatcounter": "https://complexsystemsintelligence.goatcounter.com/count"}),
]
