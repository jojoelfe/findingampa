"""
Napari manual AuNP / monomer picking (optional cleft masking).

Shipped as: finding_ampa napari-manual-select-aunps

Run from the tomogram directory (so default aunps/*.glb paths resolve).

Defaults (from tomogram cwd):
  --mrc  *_full_rec_BP_3DCTF_BIN4.mrc
  --ddw  *_full_rec_BP_3DCTF_BIN4_ddw.mrc
  --star aunps/aunp_tm_BP_active_zone_0.star

Examples:
  finding_ampa napari-manual-select-aunps
  finding_ampa napari-manual-select-aunps --between-membranes
  finding_ampa napari-manual-select-aunps --between-membranes --refresh-mask
  finding_ampa napari-manual-select-aunps --star aunps/other.star

Controls: hold m + click = add; s = save → input_manual.star
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import typer
import starfile
import napari


def _empty_points():
    return np.empty((0, 3), dtype=float)


def _resolve_one_glob(pattern: str, label: str) -> Path:
    matches = sorted(Path(".").glob(pattern))
    # Prefer non-cleft-cache / non-NOddw files when glob is broad
    if label == "ddw":
        matches = [p for p in matches if "cleft" not in p.name.lower()]
    if not matches:
        raise typer.BadParameter(
            f"No {label} file matching '{pattern}' in {Path.cwd()}. Pass --{label} explicitly."
        )
    if len(matches) > 1:
        typer.echo(f"Multiple {label} matches {pattern}; using {matches[0]}")
        for extra in matches[1:]:
            typer.echo(f"  (also found {extra})")
    return matches[0]


def _resolve_inputs(
    mrc: Optional[Path],
    star: Optional[Path],
    ddw: Optional[Path],
) -> tuple[Path, Path, Path]:
    """
    Defaults (from tomogram cwd):
      --star aunps/aunp_tm_BP_active_zone_0.star
      --mrc  *_full_rec_BP_3DCTF_BIN4.mrc   (not *_ddw.mrc)
      --ddw  *_full_rec_BP_3DCTF_BIN4_ddw.mrc
    """
    if star is None:
        star = Path("aunps") / "aunp_tm_BP_active_zone_0.star"
    if mrc is None:
        # Exclude DDW volumes that also contain BIN4 in the name
        candidates = sorted(Path(".").glob("*_full_rec_BP_3DCTF_BIN4.mrc"))
        candidates = [p for p in candidates if not p.name.endswith("_ddw.mrc")]
        if not candidates:
            raise typer.BadParameter(
                "No '*_full_rec_BP_3DCTF_BIN4.mrc' in cwd. Pass --mrc explicitly."
            )
        if len(candidates) > 1:
            typer.echo(f"Multiple BIN4 MRCs; using {candidates[0]}")
        mrc = candidates[0]
    if ddw is None:
        ddw = _resolve_one_glob("*_full_rec_BP_3DCTF_BIN4_ddw.mrc", "ddw")

    if not star.exists():
        raise typer.BadParameter(f"STAR not found: {star}")
    if not mrc.exists():
        raise typer.BadParameter(f"MRC not found: {mrc}")
    if not ddw.exists():
        raise typer.BadParameter(f"DDW not found: {ddw}")

    typer.echo(f"Using mrc:  {mrc}")
    typer.echo(f"Using ddw:  {ddw}")
    typer.echo(f"Using star: {star}")
    return mrc, star, ddw


def _get_manual_star_path(star_path: Path):
    return star_path.with_name(f"{star_path.stem}_manual.star")


def _load_existing_points(star_path: Path):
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
    """Points layer stores data/voxel ZYX (scale=1), matching STAR voxel indices."""
    rows = []

    pts = layer.data if len(layer.data) else _empty_points()

    for p in pts:
        if save_coords == "world":
            zyx = ref_layer.data_to_world(p)
        else:
            zyx = p  # already data/voxel ZYX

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


def _resolve_pre_glb(pre: Optional[Path]) -> Path:
    if pre is not None:
        return pre
    candidates = [
        Path("aunps") / "presynapticmembranes.glb",
        Path("aunps") / "presynatpticmembranes.glb",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "No presynaptic GLB found. Pass --pre-glb or place "
        "aunps/presynapticmembranes.glb in the tomogram directory."
    )


def _mesh_points_xyz(glb: Path, stride: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Load GLB vertices/normals into tomogram XYZ (same transform as analysis.py)."""
    import pymeshlab

    typer.echo(f"  loading mesh: {glb}")
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(glb))
    n_mesh = ms.mesh_number()
    typer.echo(f"    {n_mesh} mesh object(s)")
    points = []
    normals = []
    for i in range(n_mesh):
        ms.set_current_mesh(i)
        m = ms.current_mesh()
        pts = m.vertex_matrix().copy()[:, [0, 2, 1]][::stride] * np.array([10.0, -10.0, 10.0])
        nrm = m.vertex_normal_matrix().copy()[:, [0, 2, 1]][::stride] * np.array([10.0, -10.0, 10.0])
        points.append(pts)
        normals.append(nrm)
        typer.echo(f"    mesh {i+1}/{n_mesh}: {len(pts)} sampled vertices")
    if not points:
        return _empty_points(), _empty_points()
    out_p = np.concatenate(points, axis=0)
    out_n = np.concatenate(normals, axis=0)
    typer.echo(f"    total vertices: {len(out_p)}")
    return out_p, out_n


def _cleft_pairs(
    pre_pts: np.ndarray,
    pre_nrm: np.ndarray,
    post_pts: np.ndarray,
    post_nrm: np.ndarray,
    distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Paired pre/post vertices facing each other within distance (AZ logic)."""
    from scipy.spatial import cKDTree

    if len(pre_pts) == 0 or len(post_pts) == 0:
        return _empty_points(), _empty_points()

    typer.echo(
        f"  pairing pre/post within distance={distance} "
        f"({len(pre_pts)} pre × {len(post_pts)} post)..."
    )
    pre_tree = cKDTree(pre_pts)
    post_tree = cKDTree(post_pts)
    neighbors = pre_tree.query_ball_tree(post_tree, distance)

    pre_keep = []
    post_keep = []
    n_pre = len(neighbors)
    report_every = max(1, n_pre // 10)
    for i, hits in enumerate(neighbors):
        if i > 0 and i % report_every == 0:
            typer.echo(f"    pairing progress: {i}/{n_pre} pre vertices")
        if not hits:
            continue
        for j in hits:
            diff = pre_pts[i] - post_pts[j]
            if np.dot(pre_nrm[i], diff) < 0 and np.dot(post_nrm[j], diff) > 0:
                pre_keep.append(i)
                post_keep.append(j)

    if not pre_keep:
        typer.echo("    pairing done: no facing pairs found")
        return _empty_points(), _empty_points()

    pre_sel = pre_pts[np.unique(np.asarray(pre_keep, dtype=int))]
    post_sel = post_pts[np.unique(np.asarray(post_keep, dtype=int))]
    typer.echo(
        f"    pairing done: {len(pre_sel)} pre / {len(post_sel)} post cleft points"
    )
    return pre_sel, post_sel


def _cleft_voxel_mask(
    shape_zyx: tuple[int, int, int],
    pre_xyz: np.ndarray,
    post_xyz: np.ndarray,
    pad: int = 4,
) -> np.ndarray:
    """
    Boolean mask (ZYX) of voxels between nearest pre/post AZ points
    (projection parameter t in (0, 1)), within the AZ bounding box.
    Computed once and reused for MRC and DDW.
    """
    from scipy.spatial import cKDTree

    if len(pre_xyz) == 0 or len(post_xyz) == 0:
        raise ValueError("No facing pre/post membrane points within distance cutoff.")

    typer.echo(f"  computing cleft voxel mask for shape {tuple(shape_zyx)}...")
    all_xyz = np.concatenate([pre_xyz, post_xyz], axis=0)
    lo = np.floor(all_xyz.min(axis=0)).astype(int) - pad
    hi = np.ceil(all_xyz.max(axis=0)).astype(int) + pad

    # volume is Z Y X; points are X Y Z
    zyx_lo = np.array([lo[2], lo[1], lo[0]])
    zyx_hi = np.array([hi[2], hi[1], hi[0]])
    shape = np.asarray(shape_zyx)
    zyx_lo = np.clip(zyx_lo, 0, shape - 1)
    zyx_hi = np.clip(zyx_hi, 0, shape - 1)
    bbox = tuple((zyx_hi - zyx_lo + 1).tolist())
    n_query = int(np.prod(bbox))
    typer.echo(f"    bbox ZYX lo={zyx_lo.tolist()} hi={zyx_hi.tolist()} ({n_query} voxels)")

    typer.echo("    building KD trees...")
    pre_tree = cKDTree(pre_xyz)
    post_tree = cKDTree(post_xyz)

    typer.echo("    enumerating bbox voxels...")
    zz, yy, xx = np.mgrid[
        zyx_lo[0] : zyx_hi[0] + 1,
        zyx_lo[1] : zyx_hi[1] + 1,
        zyx_lo[2] : zyx_hi[2] + 1,
    ]
    query_xyz = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]).astype(float)

    typer.echo(f"    nearest-pre query ({n_query} points)...")
    _, i_pre = pre_tree.query(query_xyz, k=1)
    typer.echo(f"    nearest-post query ({n_query} points)...")
    _, i_post = post_tree.query(query_xyz, k=1)
    typer.echo("    testing between-membrane projection...")
    a = pre_xyz[i_pre]
    b = post_xyz[i_post]
    ab = b - a
    ab2 = np.einsum("ij,ij->i", ab, ab)
    ab2 = np.maximum(ab2, 1e-8)
    t = np.einsum("ij,ij->i", query_xyz - a, ab) / ab2
    between = (t > 0.0) & (t < 1.0)
    n_keep = int(between.sum())
    typer.echo(f"    cleft voxels kept: {n_keep} / {n_query}")

    mask = np.zeros(tuple(shape_zyx), dtype=bool)
    flat_idx = np.ravel_multi_index(
        (zz.ravel()[between], yy.ravel()[between], xx.ravel()[between]),
        shape_zyx,
    )
    mask.ravel()[flat_idx] = True
    typer.echo("    cleft mask ready")
    return mask


def _apply_cleft_mask(
    volume_zyx: np.ndarray,
    mask: np.ndarray,
    label: str = "volume",
) -> tuple[np.ndarray, float]:
    """Apply a precomputed cleft mask; outside voxels -> volume median."""
    typer.echo(f"  applying mask to {label}...")
    fill = float(np.median(volume_zyx))
    out = np.full_like(volume_zyx, fill)
    out[mask] = volume_zyx[mask]
    typer.echo(f"    done {label}")
    return out, fill


def napari_manual_select_aunps(
    mrc: Optional[Path] = typer.Option(
        None,
        "--mrc",
        help="BIN4 volume (default: *_full_rec_BP_3DCTF_BIN4.mrc in cwd).",
    ),
    star: Optional[Path] = typer.Option(
        None,
        "--star",
        help="Input STAR (default: aunps/aunp_tm_BP_active_zone_0.star).",
    ),
    ddw: Optional[Path] = typer.Option(
        None,
        "--ddw",
        help="DDW volume (default: *_full_rec_BP_3DCTF_BIN4_ddw.mrc in cwd).",
    ),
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
    between_membranes: bool = typer.Option(
        False,
        "--between-membranes",
        help="Mask volume to the region between pre/post synaptic membranes.",
    ),
    pre_glb: Optional[Path] = typer.Option(
        None,
        "--pre-glb",
        help="Presynaptic membranes GLB (default: aunps/presynapticmembranes.glb).",
    ),
    post_glb: Optional[Path] = typer.Option(
        None,
        "--post-glb",
        help="Postsynaptic membranes GLB (default: aunps/postsynapticmembranes.glb).",
    ),
    membrane_distance: float = typer.Option(
        28.0,
        "--membrane-distance",
        help="Max pre/post vertex distance for cleft pairing (same units as render-active-zonograms).",
    ),
    refresh_mask: bool = typer.Option(
        False,
        "--refresh-mask",
        help="Recompute and overwrite cached cleft-masked volumes.",
    ),
    cache_dir: Path = typer.Option(
        Path("cleft_masks"),
        "--cache-dir",
        help="Directory for cached cleft-masked .mrc files.",
    ),
):
    snap_mode = snap_mode.lower()
    save_coords = save_coords.lower()

    if snap_mode not in {"min", "max"}:
        raise typer.BadParameter("snap-mode must be 'min' or 'max'")

    if save_coords not in {"voxel", "world"}:
        raise typer.BadParameter("save-coords must be 'voxel' or 'world'")

    mrc, star, ddw = _resolve_inputs(mrc, star, ddw)

    import mrcfile

    def _load_mrc(path: Path):
        with mrcfile.open(path, permissive=True) as f:
            data = np.asarray(f.data).copy()
            vs = f.voxel_size
        scale = (
            float(vs.z) if getattr(vs, "z", 0) else 1.0,
            float(vs.y) if getattr(vs, "y", 0) else 1.0,
            float(vs.x) if getattr(vs, "x", 0) else 1.0,
        )
        if scale == (0.0, 0.0, 0.0):
            scale = (1.0, 1.0, 1.0)
        return data, scale

    def _write_mrc(path: Path, data: np.ndarray, scale):
        path.parent.mkdir(parents=True, exist_ok=True)
        with mrcfile.new(path, overwrite=True) as f:
            f.set_data(np.asarray(data, dtype=np.float32))
            f.voxel_size = (scale[2], scale[1], scale[0])  # x, y, z

    def _cache_is_fresh(cache_path: Path, inputs: list[Path]) -> bool:
        if not cache_path.exists():
            return False
        cache_mtime = cache_path.stat().st_mtime
        return all(cache_mtime >= p.stat().st_mtime for p in inputs if p.exists())

    def _cleft_cache_path(src: Path) -> Path:
        return cache_dir / f"{src.stem}_cleft_d{membrane_distance:g}.mrc"

    def _mask_cache_path(src: Path) -> Path:
        return cache_dir / f"{src.stem}_cleft_d{membrane_distance:g}_mask.npy"

    cleft_mask = None

    # Mask before opening napari so the full volume is never shown.
    if between_membranes:
        pre_path = _resolve_pre_glb(pre_glb)
        post_path = post_glb or (Path("aunps") / "postsynapticmembranes.glb")
        if not post_path.exists():
            raise typer.BadParameter(f"Postsynaptic GLB not found: {post_path}")

        vol_cache = _cleft_cache_path(mrc)
        mask_cache = _mask_cache_path(mrc)
        ddw_cache = _cleft_cache_path(ddw) if ddw is not None else None
        mask_inputs = [mrc, pre_path, post_path]
        if ddw is not None:
            mask_inputs.append(ddw)

        have_vol = vol_cache.exists()
        have_ddw = ddw_cache is None or ddw_cache.exists()
        can_reload = (not refresh_mask) and have_vol and have_ddw

        if can_reload:
            typer.echo("Between-membranes: reloading cached masked volumes")
            typer.echo(f"  mrc cache: {vol_cache}")
            vol_data, vol_scale = _load_mrc(vol_cache)
            typer.echo(f"  shape {vol_data.shape}")
            if mask_cache.exists():
                cleft_mask = np.load(mask_cache)
                typer.echo(f"  mask cache: {mask_cache} ({int(cleft_mask.sum())} voxels)")
            else:
                # Older caches may lack .npy — infer pick mask from non-fill voxels
                fill_est = float(np.median(vol_data))
                cleft_mask = np.abs(vol_data.astype(np.float64) - fill_est) > 1e-3
                typer.echo(
                    f"  no mask .npy; inferred pick mask ({int(cleft_mask.sum())} voxels)"
                )
                np.save(mask_cache, cleft_mask)
                typer.echo(f"  wrote mask: {mask_cache}")
            ddw_data, ddw_scale = (None, None)
            if ddw_cache is not None:
                typer.echo(f"  ddw cache: {ddw_cache}")
                ddw_data, ddw_scale = _load_mrc(ddw_cache)
                typer.echo(f"  shape {ddw_data.shape}")
        else:
            if refresh_mask:
                typer.echo("Between-membranes: --refresh-mask set; recomputing")
            else:
                typer.echo("Between-membranes: cache incomplete; computing mask")
                typer.echo(f"  expected mrc cache: {vol_cache}  exists={have_vol}")
                if ddw is not None:
                    typer.echo(f"  expected ddw cache: {ddw_cache}  exists={have_ddw}")
                typer.echo(f"  cache-dir: {cache_dir.resolve()}")

            typer.echo(f"Loading MRC: {mrc}")
            vol_data, vol_scale = _load_mrc(mrc)
            typer.echo(f"  shape {vol_data.shape}")
            ddw_data, ddw_scale = (None, None)
            if ddw is not None:
                typer.echo(f"Loading DDW: {ddw}")
                ddw_data, ddw_scale = _load_mrc(ddw)
                typer.echo(f"  shape {ddw_data.shape}")

            typer.echo(f"Between-membranes mask using:")
            typer.echo(f"  pre:  {pre_path}")
            typer.echo(f"  post: {post_path}")
            typer.echo(f"  membrane-distance: {membrane_distance}")

            pre_pts, pre_nrm = _mesh_points_xyz(pre_path)
            post_pts, post_nrm = _mesh_points_xyz(post_path)
            pre_az, post_az = _cleft_pairs(
                pre_pts, pre_nrm, post_pts, post_nrm, membrane_distance
            )
            typer.echo(
                f"  cleft surface points: pre={len(pre_az)}, post={len(post_az)}"
            )

            if ddw_data is not None and ddw_data.shape != vol_data.shape:
                raise typer.BadParameter(
                    f"DDW shape {ddw_data.shape} != MRC shape {vol_data.shape}; "
                    "cleft mask requires matching grids."
                )

            cleft_mask = _cleft_voxel_mask(vol_data.shape, pre_az, post_az)
            vol_data, _ = _apply_cleft_mask(vol_data, cleft_mask, label="mrc")
            _write_mrc(vol_cache, vol_data, vol_scale)
            np.save(mask_cache, cleft_mask)
            typer.echo(f"  wrote cache: {vol_cache}")
            typer.echo(f"  wrote mask:  {mask_cache}")

            if ddw_data is not None:
                ddw_data, _ = _apply_cleft_mask(ddw_data, cleft_mask, label="ddw")
                _write_mrc(ddw_cache, ddw_data, ddw_scale)
                typer.echo(f"  wrote cache: {ddw_cache}")

            typer.echo("  all masking done; opening napari...")
    else:
        typer.echo(f"Loading MRC: {mrc}")
        vol_data, vol_scale = _load_mrc(mrc)
        typer.echo(f"  shape {vol_data.shape}")
        ddw_data, ddw_scale = (None, None)
        if ddw is not None:
            typer.echo(f"Loading DDW: {ddw}")
            ddw_data, ddw_scale = _load_mrc(ddw)
            typer.echo(f"  shape {ddw_data.shape}")

    pick_mask = cleft_mask

    viewer = napari.Viewer()
    viewer.dims.ndisplay = 3

    # Use voxel/data coordinates (scale=1) so picks align with STAR indices.
    # MRC voxel_size scaling was sending points to the tomogram box edge.
    vol_name = "VOL_cleft" if between_membranes else "VOL"
    img_layer = viewer.add_image(
        vol_data,
        name=vol_name,
        scale=(1.0, 1.0, 1.0),
        rendering="minip",
    )

    ddw_layer = None
    if ddw_data is not None:
        ddw_name = "DDW_cleft" if between_membranes else "DDW"
        ddw_layer = viewer.add_image(
            ddw_data,
            name=ddw_name,
            scale=(1.0, 1.0, 1.0),
            rendering="minip",
        )

    mon_layer = viewer.add_points(
        name="Monomers",
        ndim=3,
        face_color=[0, 0, 0, 0],
        border_color="red",
        size=5,
        scale=(1.0, 1.0, 1.0),
    )
    mon_layer.blending = "translucent_no_depth"
    viewer.layers.selection.active = img_layer

    try:
        pts_xyz = _load_existing_points(star)

        if pts_xyz.size > 0:
            # STAR XYZ -> napari data ZYX (voxels)
            pts_zyx = pts_xyz[:, [2, 1, 0]]
            mon_layer.add(pts_zyx)

            typer.echo(f"Loaded {len(pts_zyx)} monomer points from:")
            typer.echo(f"  {star}")

    except Exception as e:
        typer.echo(f"Warning: could not load {star}: {e}")

    m_down = {"value": False}

    # Qt key filter: more reliable than bind_key when the canvas steals focus
    from qtpy.QtCore import QObject, QEvent, Qt

    class _MKeyFilter(QObject):
        def eventFilter(self, obj, event):
            if event.type() == QEvent.KeyPress and not event.isAutoRepeat():
                if event.key() == Qt.Key_M:
                    m_down["value"] = True
                    viewer.status = "m held — click to pick"
            elif event.type() == QEvent.KeyRelease and not event.isAutoRepeat():
                if event.key() == Qt.Key_M:
                    m_down["value"] = False
                    viewer.status = ""
            return False

    _m_filter = _MKeyFilter()
    viewer.window._qt_window.installEventFilter(_m_filter)
    # also on the canvas widget
    try:
        viewer.window._qt_viewer.canvas.native.installEventFilter(_m_filter)
    except Exception:
        pass

    @viewer.bind_key("m")
    def hold_m(event):
        m_down["value"] = True
        viewer.status = "m held — click to pick"
        yield
        m_down["value"] = False
        viewer.status = ""

    def pick_on_layer(active_img_layer, event):
        """Return data/voxel ZYX coordinate to add to the points layer."""
        hits = active_img_layer.get_ray_intersections(
            position=event.position,
            view_direction=event.view_direction,
            dims_displayed=event.dims_displayed,
            world=True,
        )
        if hits is None or hits[0] is None or hits[1] is None:
            viewer.status = "pick failed: no ray intersection"
            return None

        start_w, end_w = hits
        start_v = np.asarray(active_img_layer.world_to_data(start_w), dtype=float)
        end_v = np.asarray(active_img_layer.world_to_data(end_w), dtype=float)

        length_vox = np.linalg.norm(end_v - start_v)
        n_pts = max(32, int(length_vox * 4))
        line_v = np.linspace(start_v, end_v, n_pts, endpoint=True)

        arr = active_img_layer.data
        shp = np.array(arr.shape)

        idx = np.clip(np.round(line_v).astype(int), 0, shp - 1)
        vals = arr[tuple(idx.T)].astype(np.float64)

        if pick_mask is not None:
            in_cleft = pick_mask[tuple(idx.T)]
            if not np.any(in_cleft):
                viewer.status = "pick failed: click through the cleft"
                return None
            vals = np.where(in_cleft, vals, np.inf if snap_mode == "min" else -np.inf)

        sel = int(np.argmin(vals) if snap_mode == "min" else np.argmax(vals))
        if not np.isfinite(vals[sel]):
            viewer.status = "pick failed: no finite voxel on ray"
            return None

        best_v = idx[sel].astype(float)
        viewer.status = f"picked zyx={best_v.astype(int).tolist()}"
        return best_v

    def _try_add_pick(active_img_layer, event):
        if not m_down["value"]:
            viewer.status = "hold m, then click"
            return
        best_zyx = pick_on_layer(active_img_layer, event)
        if best_zyx is None:
            return
        mon_layer.add([np.asarray(best_zyx, dtype=float)])
        mon_layer.refresh()
        mon_layer.selected_data = {}
        viewer.layers.selection.active = active_img_layer
        typer.echo(f"Added pick ({len(mon_layer.data)} total)")

    @viewer.mouse_drag_callbacks.append
    def on_click(viewer, event):
        # fire once on press (non-generator) = single left-click
        active = viewer.layers.selection.active
        if not isinstance(active, napari.layers.Image):
            active = img_layer
        _try_add_pick(active, event)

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
    typer.echo("  hold 'm' + left-click = add monomer")
    typer.echo("  press 's' = save")
    typer.echo("  ESC = clear selection")
    typer.echo("  (click the volume view first so key focus is on the viewer)")
    typer.echo("")
    typer.echo("Coordinate convention:")
    typer.echo("  STAR file: X Y Z")
    typer.echo("  Napari/MRC: Z Y X")
    typer.echo("")
    typer.echo("Save output:")
    typer.echo("  input.star -> input_manual.star")
    if between_membranes:
        typer.echo("")
        typer.echo("Between-membranes: ON (volume masked to cleft)")

    napari.run()


if __name__ == "__main__":
    typer.run(napari_manual_select_aunps)
