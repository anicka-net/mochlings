#!/usr/bin/env python3
"""Layout guide generator for concept artists and image-generation models.

Renders exact walkable geometry and scale anchors at the game's follow-camera
framing using the authoritative habitat topology.

Stdlib only: uses struct and zlib for writing PNG images without external dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import zlib

from mochi.terrarium.topology import HabitatSurface, create_default_layered_topology

# Camera model constants matching terrarium_view.gd follow mode
METER_TO_PIXELS = 85.0
TERRARIUM_ORIGIN_Y = 28.0
VIEWPORT_WIDTH = 1280
VIEWPORT_HEIGHT = 800

# Output image size: the 1280x772 area below the 28 px top strip
OUTPUT_WIDTH = 1280
OUTPUT_HEIGHT = 772

# Colors
COLOR_BG = (128, 128, 128)          # Mid grey background
COLOR_FLAT = (255, 0, 0)             # Pure red walk line for flat surfaces
COLOR_RAMP = (255, 140, 0)           # Orange walk line for ramps
COLOR_MASS = (200, 200, 200)         # Light grey minimum solid mass
COLOR_CYAN = (0, 200, 255)           # Cyan scale reference bar


def make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    """Create a standard PNG chunk with length, type, payload, and CRC32."""
    length = struct.pack(">I", len(data))
    crc = struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
    return length + chunk_type + data + crc


def write_png_rgb(filename: str | Path, width: int, height: int, rgb_bytes: bytearray | bytes) -> None:
    """Write an uncompressed RGB byte array to a standard PNG file using zlib."""
    signature = b"\x89PNG\r\n\x1a\n"
    # IHDR: width(4), height(4), bit_depth=8, color_type=2 (Truecolor RGB), comp=0, filter=0, interlace=0
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = make_png_chunk(b"IHDR", ihdr_data)

    stride = width * 3
    raw_scanlines = bytearray(height * (stride + 1))
    for y in range(height):
        offset_raw = y * (stride + 1)
        raw_scanlines[offset_raw] = 0  # Filter type 0 (None)
        raw_scanlines[offset_raw + 1 : offset_raw + 1 + stride] = rgb_bytes[y * stride : (y + 1) * stride]

    compressed = zlib.compress(bytes(raw_scanlines), level=6)
    idat = make_png_chunk(b"IDAT", compressed)
    iend = make_png_chunk(b"IEND", b"")

    target = Path(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as f:
        f.write(signature + ihdr + idat + iend)


def set_pixel(buf: bytearray, width: int, height: int, x: int, y: int, r: int, g: int, b: int) -> None:
    """Set a single pixel RGB value if within canvas bounds."""
    if 0 <= x < width and 0 <= y < height:
        idx = (y * width + x) * 3
        buf[idx] = r
        buf[idx + 1] = g
        buf[idx + 2] = b


def sim_to_image_coords(sim_x: float, sim_y: float, scroll_x: float, scroll_y: float) -> tuple[float, float]:
    """Map sim coordinates (meters) to 1280x772 image coordinates (pixels).

    In terrarium_view.gd:
      screen_x = 0.0 + sim_x * 85.0 - scroll_x
      screen_y = 28.0 + sim_y * 85.0 - scroll_y
    The output image starts at screen_y = 28.0:
      img_x = screen_x = sim_x * 85.0 - scroll_x
      img_y = screen_y - 28.0 = sim_y * 85.0 - scroll_y
    """
    img_x = sim_x * METER_TO_PIXELS - scroll_x
    img_y = sim_y * METER_TO_PIXELS - scroll_y
    return img_x, img_y


def is_surface_visible(
    s: HabitatSurface,
    scroll_x: float,
    scroll_y: float,
    img_w: int = OUTPUT_WIDTH,
    img_h: int = OUTPUT_HEIGHT,
) -> tuple[bool, float, float, float, float]:
    """Check if surface intersects the 1280x772 image and return screen-space endpoints."""
    x0, y0 = sim_to_image_coords(s.x_start, s.y_start, scroll_x, scroll_y)
    x1, y1 = sim_to_image_coords(s.x_end, s.y_end, scroll_x, scroll_y)

    # Check horizontal bounds
    min_x = min(x0, x1)
    max_x = max(x0, x1)
    if max_x < 0 or min_x >= img_w:
        return False, x0, y0, x1, y1

    # Check vertical bounds including walk line and solid mass band (extends 40 px down)
    min_y = min(y0, y1) - 4
    max_y = max(y0, y1) + 45
    if max_y < 0 or min_y >= img_h:
        return False, x0, y0, x1, y1

    return True, x0, y0, x1, y1


def render_guide_frame(
    surfaces: list[HabitatSurface],
    scroll_x: float,
    scroll_y: float,
) -> tuple[bytearray, list[dict], dict]:
    """Render layout guide canvas and calculate metadata for visible surfaces."""
    buf = bytearray([COLOR_BG[0], COLOR_BG[1], COLOR_BG[2]] * (OUTPUT_WIDTH * OUTPUT_HEIGHT))

    visible_surface_info = []
    visible_surfaces_with_coords = []

    for s in surfaces:
        visible, x0, y0, x1, y1 = is_surface_visible(s, scroll_x, scroll_y)
        if visible:
            visible_surface_info.append({
                "id": s.id,
                "is_ramp": s.is_ramp,
                "level": s.level,
                "zone_id": s.zone_id,
                "endpoints": [
                    [round(x0, 2), round(y0, 2)],
                    [round(x1, 2), round(y1, 2)],
                ],
                "start": [round(x0, 2), round(y0, 2)],
                "end": [round(x1, 2), round(y1, 2)],
            })
            visible_surfaces_with_coords.append((s, x0, y0, x1, y1))

    if not visible_surfaces_with_coords:
        # Fallback empty creature bar if no surfaces visible
        creature_bar = {
            "x": 24,
            "y_bottom": 700,
            "y_top": 605,
            "height": 95,
            "tick_width": 10,
            "surface_id": None,
        }
        return buf, visible_surface_info, creature_bar

    # Pass 1: Draw minimum solid mass bands under all surfaces
    # "below each walk line draw a 4 px light-grey (200,200,200) 'minimum solid mass' band
    #  starting 2 px under the line and extending 40 px down"
    for s, x0, y0, x1, y1 in visible_surfaces_with_coords:
        dx = x1 - x0
        start_x_i = max(0, int(math.floor(x0)))
        end_x_i = min(OUTPUT_WIDTH - 1, int(math.ceil(x1)))
        for xi in range(start_x_i, end_x_i + 1):
            t = (xi - x0) / dx if dx != 0 else 0.0
            t = max(0.0, min(1.0, t))
            y_val = y0 + t * (y1 - y0)
            y_center = int(round(y_val))

            # Walk line is 3 px thick (y_center - 1 to y_center + 1).
            # Gap of 2 px under line: y_center + 2 is gap.
            # Mass band starts 2 px under the line: y_center + 3 to y_center + 42 (40 px tall).
            mass_y_start = y_center + 3
            mass_y_end = mass_y_start + 40
            for yi in range(mass_y_start, mass_y_end):
                set_pixel(buf, OUTPUT_WIDTH, OUTPUT_HEIGHT, xi, yi, COLOR_MASS[0], COLOR_MASS[1], COLOR_MASS[2])

    # Pass 2: Draw walk lines (3 px thick, pure red for flat, orange for ramps)
    for s, x0, y0, x1, y1 in visible_surfaces_with_coords:
        line_color = COLOR_RAMP if s.is_ramp else COLOR_FLAT
        dx = x1 - x0
        start_x_i = max(0, int(math.floor(x0)))
        end_x_i = min(OUTPUT_WIDTH - 1, int(math.ceil(x1)))

        prev_y = None
        for xi in range(start_x_i, end_x_i + 1):
            t = (xi - x0) / dx if dx != 0 else 0.0
            t = max(0.0, min(1.0, t))
            y_val = y0 + t * (y1 - y0)
            y_center = int(round(y_val))

            # Connect any vertical steps for steep slopes
            y_min_span = y_center - 1
            y_max_span = y_center + 1
            if prev_y is not None:
                step_min = min(prev_y, y_center) - 1
                step_max = max(prev_y, y_center) + 1
                y_min_span = min(y_min_span, step_min)
                y_max_span = max(y_max_span, step_max)
            prev_y = y_center

            for yi in range(y_min_span, y_max_span + 1):
                set_pixel(buf, OUTPUT_WIDTH, OUTPUT_HEIGHT, xi, yi, line_color[0], line_color[1], line_color[2])

    # Pass 3: Scale reference bar
    # "Draw a cyan (0,200,255) vertical bar 3 px wide at x=24 from the walk line of the
    #  lowest visible surface upward by 95 px with a 10 px tick at the top"
    # Find the lowest visible surface (maximum screen y)
    lowest_surf, l_x0, l_y0, l_x1, l_y1 = max(
        visible_surfaces_with_coords,
        key=lambda item: (max(item[2], item[4]), not item[0].is_ramp),
    )

    # Determine walk line y-level for the lowest surface
    if lowest_surf.is_ramp and (l_x1 - l_x0) != 0:
        t_24 = (24.0 - l_x0) / (l_x1 - l_x0)
        t_24 = max(0.0, min(1.0, t_24))
        y_walk = l_y0 + t_24 * (l_y1 - l_y0)
    else:
        y_walk = l_y0

    y_bottom = int(round(y_walk))
    y_top = y_bottom - 95

    # Draw vertical bar 3 px wide at x=24 (columns 24, 25, 26)
    for xi in [24, 25, 26]:
        for yi in range(y_top, y_bottom + 1):
            set_pixel(buf, OUTPUT_WIDTH, OUTPUT_HEIGHT, xi, yi, COLOR_CYAN[0], COLOR_CYAN[1], COLOR_CYAN[2])

    # Draw 10 px tick at the top extending right from x=24
    for xi in range(24, 34):
        set_pixel(buf, OUTPUT_WIDTH, OUTPUT_HEIGHT, xi, y_top, COLOR_CYAN[0], COLOR_CYAN[1], COLOR_CYAN[2])

    creature_bar = {
        "x": 24,
        "y_bottom": y_bottom,
        "y_top": y_top,
        "height": 95,
        "tick_width": 10,
        "surface_id": lowest_surf.id,
    }

    return buf, visible_surface_info, creature_bar


def generate_guides(manifest_path: str | Path, out_dir: str | Path) -> list[str]:
    """Generate layout guide PNGs and sidecar JSONs for matching manifest frames."""
    manifest_p = Path(manifest_path)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)

    topology = create_default_layered_topology()
    surfaces = list(topology.surfaces.values()) if isinstance(topology.surfaces, dict) else list(topology.surfaces)

    generated_frames = []

    for frame in manifest_data.get("frames", []):
        frame_name = frame.get("name", "")
        # Process every frame starting with "zone_" plus "idle_follow"
        if not (frame_name.startswith("zone_") or frame_name == "idle_follow"):
            continue

        scroll = frame.get("scroll", [0.0, 0.0])
        scroll_x, scroll_y = float(scroll[0]), float(scroll[1])

        buf, surface_info, creature_bar = render_guide_frame(surfaces, scroll_x, scroll_y)

        # Output file paths
        png_path = out_p / f"guide_{frame_name}.png"
        json_path = out_p / f"guide_{frame_name}.json"

        write_png_rgb(png_path, OUTPUT_WIDTH, OUTPUT_HEIGHT, buf)

        sidecar_data = {
            "frame": frame_name,
            "scroll": [scroll_x, scroll_y],
            "viewport": [OUTPUT_WIDTH, OUTPUT_HEIGHT],
            "meter_to_pixels": METER_TO_PIXELS,
            "surfaces": surface_info,
            "visible_surface_ids": [s["id"] for s in surface_info],
            "creature_bar": creature_bar,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(sidecar_data, f, indent=2)

        generated_frames.append(frame_name)
        print(f"Generated {png_path} and {json_path}")

    return generated_frames


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate walkable layout guides for concept generation."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="artifacts/visual/manifest.json",
        help="Path to screenshot harness manifest.json (default: artifacts/visual/manifest.json)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="art/guides",
        help="Output directory for guide images and JSON sidecars (default: art/guides)",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    frames = generate_guides(args.manifest, args.out)
    print(f"Successfully generated layout guides for {len(frames)} frames in {args.out}")


if __name__ == "__main__":
    main()
