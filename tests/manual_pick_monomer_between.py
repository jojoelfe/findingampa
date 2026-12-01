#!/usr/bin/env python3
"""
Deprecated entrypoint — use the finding_ampa CLI instead:

  finding_ampa napari-manual-select-aunps --mrc ... --star ... [--between-membranes]

Implementation lives in:
  src/findingampa/napari_manual_select_aunps.py
"""

from findingampa.napari_manual_select_aunps import napari_manual_select_aunps
import typer

if __name__ == "__main__":
    typer.run(napari_manual_select_aunps)
