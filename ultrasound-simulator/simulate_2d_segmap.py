#!/usr/bin/env python3
"""Simulate a phased-array B-mode image of the 2D labelmap scene in data/.

Pipeline:
  1. Snap the anti-aliased labelmap to the colormap (nearest colour per pixel).
  2. Register the tissues. A tissue_class that is already in the ray tracer's material
     registry (blood, liver, ...) uses that entry. Any other tissue_class is added with the
     values from labelmap_meta.json (Materials.add_material).
  3. Turn each tissue into closed 3D geometry: marching squares on the tissue mask with its
     holes filled, extruded along the elevation axis. Tissues nested in holes of other
     tissues become nested solids, which the tracer handles by object id.
  4. Simulate with a phased array at the sector apex, then apply the post-processing from
     post_proc_settings.json (TGC residual, reject, dynamic range).

Coordinates (mm): probe and sector apex at the origin, z is depth (beam direction), x is
lateral, y is elevation. Labelmap pixel (row, col) maps to z = (row + 0.5) * spacing - apex_y
and x = (col + 0.5) * spacing - apex_x, with apex_mm = [y, x] from transducer_settings.json.

Needs the CUDA build of ultrasound_simulator, including Materials.add_material.
The geometry helpers below use only numpy, scipy and contourpy.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from contourpy import contour_generator
from PIL import Image
from scipy.ndimage import binary_fill_holes

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# The labelmap's background and outside-the-fan labels become the world background, not meshes.
BACKGROUND_LABELS = ("Background", "Non-sector area")

# Phased array width. array_width_mm in transducer_settings.json is a dead value, so the
# simulator's default width is used.
PHASED_ARRAY_WIDTH_MM = 20.0

# Half-thickness of each tissue's extrusion along elevation (y), in mm. The beams of a phased
# array lie in the y = 0 plane, so the open end caps at y = +/- this value are never hit.
EXTRUDE_HALF_MM = 40.0

# Outlines enclosing fewer pixels than this (in pixel units) are dropped. They are specks from
# colour noise and would only give degenerate triangles.
MIN_OUTLINE_AREA_PX = 10.0

# A pixel further than this from every colormap colour is a blend at a boundary, or a shifted
# colour. It is still assigned to the nearest colour and reported.
FAR_COLOUR_DISTANCE = 20.0

# Tissue classes mapped onto a registry material instead of being added from
# labelmap_meta.json. cardiac_muscle uses muscle for now.
REGISTRY_ALIASES = {"cardiac_muscle": "muscle"}

# The simulator applies a fixed receive TGC of 0 dB at 0 cm rising to 28 dB at 40 cm
# (csrc/core/raytracing_ultrasound_simulator.cpp, create_piece_wise_tgc). The Python API
# cannot change it, so only the difference to the post-processing TGC is applied here.
SIM_TGC_DEPTH_CM = (0.0, 40.0)
SIM_TGC_GAIN_DB = (0.0, 28.0)


def load_json(name):
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


def snap_to_colormap(rgb, colormap):
    """Give every pixel the label of the nearest colormap colour (RGB distance).

    Anti-aliased boundary pixels blend two tissues, and the labelmap's tissue colours are not
    exactly the colormap values, so most pixels are a little off. The nearest colour assigns
    each pixel to one tissue. Returns (label index map (H, W), label names, distance (H, W) from
    each pixel to its nearest colormap colour).
    """
    names = list(colormap)
    palette = np.array([colormap[name] for name in names], dtype=np.float32)
    diff = rgb[..., None, :].astype(np.float32) - palette  # (H, W, K, 3)
    dist2 = np.einsum("hwkc,hwkc->hwk", diff, diff)
    return dist2.argmin(axis=-1), names, np.sqrt(dist2.min(axis=-1))


def in_registry(materials, name):
    try:
        materials.get_index(name)
        return True
    except RuntimeError:  # the binding raises RuntimeError for an unknown name
        return False


def register_materials(materials, acoustics, names):
    """Return {label: material name}, registering the tissues the registry does not have.

    Labels that share a tissue_class must have identical acoustic values, because the
    tissue_class is the material name.
    """
    label_material = {}
    tissues = {}
    for name in names:
        props = acoustics[name]
        tissue = props["tissue_class"]
        if tissue in tissues and tissues[tissue] != props:
            raise ValueError(f"labels with tissue_class {tissue!r} have different acoustic values")
        tissues[tissue] = props
        label_material[name] = REGISTRY_ALIASES.get(tissue, tissue)

    import ultrasound_simulator.cuda as rs  # needs the CUDA build

    for tissue, props in tissues.items():
        material_name = REGISTRY_ALIASES.get(tissue, tissue)
        if in_registry(materials, material_name):
            continue
        materials.add_material(
            material_name,
            rs.Material(
                impedance=props["impedance"],
                attenuation=props["attenuation"],
                speed_of_sound=props["speed_of_sound"],
                mu0=props["m0"],
                mu1=props["m1"],
                sigma=props["s0"],
                specularity=props["g"],
            ),
        )
    return label_material


def signed_area(x, z):
    """Shoelace area of a closed polygon. Positive when counter-clockwise in the (x, z) plane."""
    return 0.5 * np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)


def tissue_outlines(mask, spacing, apex):
    """Outer outlines of a tissue mask, in mm, counter-clockwise in the (x, z) plane.

    Holes are filled first, so every tissue nested in a hole is enclosed by the tissue around
    it. Contour loops with negative area are hole boundaries and are dropped, as are specks
    smaller than MIN_OUTLINE_AREA_PX.
    """
    filled = binary_fill_holes(mask)
    padded = np.pad(filled, 1).astype(np.float64)  # closes contours that touch the image edge
    rows, cols = padded.shape
    grid_x = np.arange(cols) - 1.0  # pixel index of each padded column
    grid_y = np.arange(rows) - 1.0
    generator = contour_generator(grid_x, grid_y, padded)

    outlines = []
    for loop in generator.lines(0.5):
        if np.allclose(loop[0], loop[-1]):
            loop = loop[:-1]
        if len(loop) < 3:
            continue
        area_px = signed_area(loop[:, 0], loop[:, 1])
        if area_px < MIN_OUTLINE_AREA_PX:  # negative: hole boundary; small: speck
            continue
        # Pixel index -> mm. Pixel centres are (index + 0.5) * spacing from the image corner.
        x = (loop[:, 0] + 0.5) * spacing - apex[1]
        z = (loop[:, 1] + 0.5) * spacing - apex[0]
        outlines.append(np.stack([x, z], axis=1))
    return outlines


def extrude_outline(outline, half_thickness):
    """Side walls of a prism over a counter-clockwise outline, spanning y in [-h, +h].

    Returns (vertices float32 (2N, 3), triangle indices uint32 (2N, 3), normals float32 (2N, 3)).
    Vertex i is the bottom point and vertex N + i the top point above it. Each wall normal is the
    outward normal of the outline, so the triangles face away from the tissue.
    """
    x, z = outline[:, 0], outline[:, 1]
    n = len(outline)
    # Outward normal of a counter-clockwise polygon: tangent (tx, tz) -> (tz, -tx).
    tx = np.roll(x, -1) - np.roll(x, 1)
    tz = np.roll(z, -1) - np.roll(z, 1)
    length = np.maximum(np.hypot(tx, tz), 1e-12)
    nx, nz = tz / length, -tx / length

    bottom = np.stack([x, np.full(n, -half_thickness), z], axis=1)
    top = np.stack([x, np.full(n, half_thickness), z], axis=1)
    vertices = np.concatenate([bottom, top]).astype(np.float32)
    normals = np.concatenate(
        [np.stack([nx, np.zeros(n), nz], axis=1)] * 2
    ).astype(np.float32)

    i = np.arange(n)
    j = (i + 1) % n
    tri_a = np.stack([i, n + j, j], axis=1)  # bottom i, top j, bottom j
    tri_b = np.stack([i, n + i, n + j], axis=1)  # bottom i, top i, top j
    indices = np.concatenate([tri_a, tri_b]).astype(np.uint32)
    return vertices, indices, normals


def build_tissue_meshes(labels, names, label_material, materials, spacing, apex):
    import ultrasound_simulator.cuda as rs  # needs the CUDA build

    meshes = []
    for k, name in enumerate(names):
        if name in BACKGROUND_LABELS:
            continue
        mask = labels == k
        if not mask.any():
            continue
        material_id = materials.get_index(label_material[name])
        for outline in tissue_outlines(mask, spacing, apex):
            vertices, indices, normals = extrude_outline(outline, EXTRUDE_HALF_MM)
            meshes.append(rs.Mesh(vertices, indices, normals, material_id))
    return meshes


def post_process(bmode_db, depth_mm, post):
    """Turn the simulator's dB image into a display image in [0, 1].

    bmode_db is (rows, cols) in dB with 0 dB at the strongest echo. depth_mm is the depth of each
    row. The receive TGC residual is added, echoes below the reject threshold are removed, and the
    result is mapped onto the dynamic range.
    """
    depth_cm = depth_mm / 10.0
    builtin_db = np.interp(depth_cm, SIM_TGC_DEPTH_CM, SIM_TGC_GAIN_DB)
    residual_db = post["tgc_db_per_cm"] * depth_cm - builtin_db
    img = bmode_db + residual_db[:, None]

    dr = post["dynamic_range_db"]
    img[img < -post["reject_threshold_db"]] = -dr
    return np.clip((img + dr) / dr, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "simulate_2d_segmap.png",
        help="Where to save the figure (labelmap next to the B-mode image).",
    )
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    import ultrasound_simulator.cuda as rs  # needs the CUDA build

    # ---- Configuration ----------------------------------------------------------------
    meta = load_json("labelmap_meta.json")
    transducer = load_json("transducer_settings.json")
    post = load_json("post_proc_settings.json")

    if transducer["kind"] != "phased" or transducer["radius_mm"] != 0:
        raise ValueError("this script models a phased array with radius_mm 0")

    spacing = float(meta["pixel_spacing_mm"])
    apex = tuple(float(v) for v in transducer["apex_mm"])  # [y, x]
    colormap = meta["colormap"]
    acoustics = meta["acoustics"]
    if set(colormap) != set(acoustics):
        raise ValueError("colormap and acoustics must list the same labels")

    # The background tissue's speed of sound (m/s -> mm/us) is the probe's assumed speed.
    speed_mm_per_us = acoustics["Background"]["speed_of_sound"] / 1000.0
    t_far = float(transducer["max_depth_mm"])
    fan_deg = float(transducer["fan_angle_deg"])

    # ---- 1. Labelmap -> labels ----------------------------------------------------------
    rgb = np.asarray(Image.open(DATA / "labelmap.png").convert("RGB"))
    labels, names, distance = snap_to_colormap(rgb, colormap)
    height, width = labels.shape
    far = int(np.count_nonzero(distance > FAR_COLOUR_DISTANCE))
    print(
        f"labelmap {width}x{height} px; {far} px ({100 * far / distance.size:.1f}%) are more than "
        f"{FAR_COLOUR_DISTANCE:g} levels from their nearest colormap colour (snapped to it)"
    )
    for k, name in enumerate(names):
        print(f"  {name:24s} {int(np.count_nonzero(labels == k)):7d} px")

    # ---- 2. Materials -------------------------------------------------------------------
    materials = rs.Materials()
    label_material = register_materials(materials, acoustics, names)
    print("label -> material:")
    for name in names:
        print(f"  {name:24s} -> {label_material[name]}")

    # ---- 3. Geometry --------------------------------------------------------------------
    world = rs.World(label_material["Background"])
    meshes = build_tissue_meshes(labels, names, label_material, materials, spacing, apex)
    for mesh in meshes:
        world.add(mesh)
    print(f"added {len(meshes)} tissue meshes to the world")

    # ---- 4. Simulation ------------------------------------------------------------------
    probe = rs.PhasedArrayProbe(
        rs.Pose(position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0]),
        num_elements_x=int(transducer["num_elements"]),
        width=PHASED_ARRAY_WIDTH_MM,
        sector_angle=fan_deg,
        frequency=float(transducer["center_frequency"]) / 1e6,
        speed_of_sound=speed_mm_per_us,
    )

    # Output grid with the labelmap's pixel spacing, covering the fan at t_far.
    half_angle = np.deg2rad(fan_deg) / 2.0
    b_width = int(round(2.0 * t_far * np.sin(half_angle) / spacing))
    b_height = int(round(t_far / spacing))

    simulator = rs.RaytracingUltrasoundSimulator(world, materials)
    sim_params = rs.SimParams()
    sim_params.conv_psf = True
    sim_params.t_far = t_far
    sim_params.buffer_size = 4096
    sim_params.b_mode_size = (b_width, b_height)
    bmode_db = simulator.simulate(probe, sim_params)

    min_x, max_x = simulator.get_min_x(), simulator.get_max_x()
    min_z, max_z = simulator.get_min_z(), simulator.get_max_z()
    depth_mm = min_z + (np.arange(bmode_db.shape[0]) + 0.5) * (max_z - min_z) / bmode_db.shape[0]
    display = post_process(bmode_db, depth_mm, post)
    print(f"B-mode {bmode_db.shape[1]}x{bmode_db.shape[0]} px, "
          f"x [{min_x:.1f}, {max_x:.1f}] mm, z [{min_z:.1f}, {max_z:.1f}] mm")

    # ---- Figure -------------------------------------------------------------------------
    palette = np.array([colormap[name] for name in names], dtype=np.float64) / 255.0
    label_extent = [-apex[1], width * spacing - apex[1], height * spacing - apex[0], -apex[0]]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    axes[0].imshow(palette[labels], extent=label_extent, aspect="equal")
    axes[0].set_title("Labelmap (colours snapped to colormap)")
    axes[1].imshow(display, cmap="gray", extent=[min_x, max_x, max_z, min_z], aspect="equal")
    freq_mhz = transducer["center_frequency"] / 1e6
    axes[1].set_title(f"Simulated B-mode, phased array {freq_mhz:g} MHz")
    for ax in axes:
        ax.set_xlabel("Lateral x (mm)")
        ax.set_ylabel("Depth z (mm)")
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
