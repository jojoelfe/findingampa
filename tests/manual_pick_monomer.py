#!/usr/bin/env python3
"""
Manual monomer picking tool for napari.

STAR coordinates are true X Y Z.
Napari/MRC data coordinates are Z Y X.

Controls:
  hold m + drag = add monomer
  press s = save

When saving:
  input.star -> input_manual.star
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer
import starfile
import napari

app = typer.Typer(add_completion=False)


def _empty_points():
    return np.empty((0, 3), dtype=float)


def _get_manual_star_path(star_path: Path):
    """
    example:
      input.star -> input_manual.star
    """
    return star_path.with_name(f"{star_path.stem}_manual.star")


def _load_existing_points(star_path: Path):
    """
    Load STAR with true X Y Z coordinates.
    Return STAR XYZ.
    """
    if not star_path.exists():
        return _empty_points()

    table = starfile.read(star_path)

    if isinstance(table, dict):
        table = next(iter(table.values()))

    required = {"faCoordinateX", "faCoordinateY", "faCoordinateZ"}
    if not required.issubset(table.columns):
        raise ValueError(
            f"{star_path} missing required columns: "
            "faCoordinateX, faCoordinateY, faCoordinateZ"
        )

    pts_xyz = table[
        ["faCoordinateX", "faCoordinateY", "faCoordinateZ"]
    ].to_numpy(dtype=float)

    return pts_xyz if pts_xyz.size > 0 else _empty_points()


def _save_points(out_star_path: Path, layer, save_coords: str, ref_layer):
    """
    Save STAR as true X Y Z.

    Napari/data coords are Z Y X:
      data Z Y X -> STAR X Y Z
    """
    rows = []

    def _to_data_zyx(world_zyx):
        return ref_layer.world_to_data(world_zyx)

    pts_world = layer.data if len(layer.data) else _empty_points()

    for p_world in pts_world:
        if save_coords == "world":
            zyx = p_world
        else:
            zyx = _to_data_zyx(p_world)

        # Z Y X -> X Y Z
        x = float(zyx[2])
        y = float(zyx[1])
        z = float(zyx[0])

        rows.append(
            dict(
                faCoordinateX=x,
                faCoordinateY=y,
                faCoordinateZ=z,
                active_zone=0,
                postsynapse=False,
            )
        )

    if not rows:
        typer.echo("No points to save.")
        return

    df = pd.DataFrame(rows)

    starfile.write(df, out_star_path, overwrite=True)

    typer.echo(f"Saved {len(df)} monomer points to:")
    typer.echo(f"  {out_star_path}")


@app.command()
def main(
    mrc: Path = typer.Option(..., "--mrc", help="Path to BIN4 or target .mrc volume."),
    star: Path = typer.Option(..., "--star", help="Input STAR file path."),
    ddw: Optional[Path] = typer.Option(None, "--ddw", help="Optional DDW .mrc volume."),
    snap_mode: str = typer.Option(
        "min",
        "--snap-mode",
        help="Pick along ray by 'min' or 'max' intensity.",
        case_sensitive=False,
    ),
    save_coords: str = typer.Option(
        "voxel",
        "--save-coords",
        help="'voxel' to save voxel indices, 'world' to save world coords.",
        case_sensitive=False,
    ),
):
    snap_mode = snap_mode.lower()
    save_coords = save_coords.lower()

    if snap_mode not in {"min", "max"}:
        raise typer.BadParameter("snap-mode must be 'min' or 'max'")

    if save_coords not in {"voxel", "world"}:
        raise typer.BadParameter("save-coords must be 'voxel' or 'world'")

    if not mrc.exists():
        raise typer.BadParameter(f"MRC not found: {mrc}")

    if ddw is not None and not ddw.exists():
        raise typer.BadParameter(f"DDW not found: {ddw}")

    viewer = napari.Viewer()

    img_layer = viewer.open(
        str(mrc),
        plugin="napari-mrcfile-reader",
        name="VOL",
    )[0]

    img_layer.rendering = "minip"
    viewer.dims.ndisplay = 3

    if ddw is not None:
        ddw_layer = viewer.open(
            str(ddw),
            plugin="napari-mrcfile-reader",
            name="DDW",
        )[0]

        ddw_layer.rendering = "minip"

    mon_layer = viewer.add_points(
        name="Monomers",
        ndim=3,
        face_color=[0, 0, 0, 0],
        border_color="red",
        size=5,
    )

    mon_layer.blending = "translucent_no_depth"

    # Load existing STAR:
    # STAR true X Y Z -> Napari Z Y X
    try:
        pts_xyz = _load_existing_points(star)

        if pts_xyz.size > 0:
            pts_zyx = pts_xyz[:, [2, 1, 0]]

            pts_world = np.array([
                img_layer.data_to_world(p)
                for p in pts_zyx
            ])

            mon_layer.add(pts_world)

            typer.echo(f"Loaded {len(pts_world)} monomer points from:")
            typer.echo(f"  {star}")

    except Exception as e:
        typer.echo(f"Warning: could not load {star}: {e}")

    m_down = False

    @viewer.bind_key("m")
    def hold_m(event):
        nonlocal m_down
        m_down = True
        yield
        m_down = False

    def pick_on_layer(active_img_layer, event):
        start_w, end_w = active_img_layer.get_ray_intersections(
            position=event.position,
            view_direction=event.view_direction,
            dims_displayed=event.dims_displayed,
            world=True,
        )

        start_v = active_img_layer.world_to_data(start_w)
        end_v = active_img_layer.world_to_data(end_w)

        length_vox = np.linalg.norm(end_v - start_v)

        n_pts = max(8, int(length_vox * 2))

        line_v = np.linspace(start_v, end_v, n_pts, endpoint=True)

        arr = active_img_layer.data
        shp = np.array(arr.shape)

        idx = np.clip(
            np.round(line_v).astype(int),
            0,
            shp - 1
        )

        vals = arr[tuple(idx.T)]

        sel = (
            np.argmin(vals)
            if snap_mode == "min"
            else np.argmax(vals)
        )

        best_v = idx[sel].astype(float)

        best_w = active_img_layer.data_to_world(best_v)

        return best_w

    @viewer.mouse_drag_callbacks.append
    def on_drag(viewer, event):
        nonlocal m_down

        if not m_down:
            return

        active = viewer.layers.selection.active

        if not isinstance(active, napari.layers.Image):
            active = img_layer

        best_world = pick_on_layer(active, event)

        mon_layer.add([best_world])

        mon_layer.selected_data = {}

    @viewer.bind_key("s")
    def save_points(event=None):
        out_star = _get_manual_star_path(star)

        _save_points(
            out_star_path=out_star,
            layer=mon_layer,
            save_coords=save_coords,
            ref_layer=img_layer,
        )

    typer.echo("Controls:")
    typer.echo("  hold 'm' + drag = add monomer")
    typer.echo("  press 's' = save")
    typer.echo("  ESC = clear selection")
    typer.echo("")
    typer.echo("Coordinate convention:")
    typer.echo("  STAR file: X Y Z")
    typer.echo("  Napari/MRC: Z Y X")
    typer.echo("")
    typer.echo("Save output:")
    typer.echo("  input.star -> input_manual.star")

    napari.run()


if __name__ == "__main__":
    app()