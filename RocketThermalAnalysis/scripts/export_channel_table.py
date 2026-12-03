"""
export_channel_table.py
Dump a fixed-step (default 5 mm) table of channel dimensions so an external
thermal solver can run the same geometry. Includes axial position, gas-side
inner radius, channel count (handles bifurcation), channel cross-section,
hot-wall thickness, hydraulic diameter, and total flow area.

Usage:
    python scripts/export_channel_table.py [config.toml] [step_mm] [out.txt]

Defaults: configs/the5k_2p5kn_cucrzr.toml, 5 mm step, exports/channel_table.txt.
"""
import sys
from pathlib import Path
import numpy as np

# Project root on path so plain imports work whether run from RTA/ or repo root
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from cea_interface import get_cea_for_analysis
from channel_builder import build_channel_geometry
from config_loader import load_config
from geometry import size_engine, nozzle_radius


def main():
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 \
        else _HERE.parent / "configs" / "the5k_2p5kn_cucrzr.toml"
    step_mm = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 \
        else _HERE.parent / "exports" / "channel_table.txt"

    config = load_config(cfg_path)
    cea = get_cea_for_analysis(config)
    geom = size_engine(config, cea)
    chan, info = build_channel_geometry(config, geom)

    L_total = info["L_total"]
    x_throat = info["x_throat"]
    dx_fine = chan.x_j[1] - chan.x_j[0]

    # Build the export grid at the requested step, plus include the throat as
    # an exact station so the friend's solver hits it cleanly.
    x_grid = np.arange(0.0, L_total + 1e-9, step_mm * 1e-3)
    if not np.isclose(x_grid, x_throat).any():
        x_grid = np.sort(np.append(x_grid, x_throat))
    x_grid = x_grid[x_grid <= L_total]

    def interp(arr, x):
        return float(np.interp(x, chan.x_j, arr))

    rows = []
    for x in x_grid:
        r_inner = nozzle_radius(x, geom, dx_fine)
        N = interp(chan.n_chan, x)
        w = interp(chan.chan_w, x) * 1e3        # mm
        h = interp(chan.chan_h, x) * 1e3        # mm
        land = interp(chan.chan_land, x) * 1e3  # mm
        t_w = interp(chan.chan_t, x) * 1e3      # mm
        # Hydraulic diameter for rectangular channel
        D_h = (2.0 * w * h / (w + h)) if (w + h) > 0 else 0.0
        # Per-channel flow area + total
        A_one = w * h                  # mm²
        A_tot = A_one * N              # mm²
        rows.append((x * 1e3, r_inner * 1e3, N, w, h, land, t_w, D_h, A_one, A_tot))

    header = [
        "# Channel geometry table for external thermal-solver cross-check.",
        f"# Config:    {cfg_path}",
        f"# Engine:    F_vac={config.F_vac:.0f} N, P_c={config.P_c/1e5:.1f} bar, "
        f"OF={config.OF}, propellants={config.fuel}/{config.oxidizer}",
        f"# Material:  {config.wall_material}, k={config.wall_k} W/m·K",
        f"# Geometry:  L_total={L_total*1e3:.2f} mm, "
        f"L_chamber={geom.L_c*1e3:.2f} mm, "
        f"L_nozzle={geom.L_nozzle*1e3:.2f} mm",
        f"# Throat:    x={x_throat*1e3:.2f} mm, R_t={geom.R_t*1e3:.3f} mm, "
        f"R_c={geom.R_c*1e3:.3f} mm, exp_ratio={config.exp_ratio:.2f}",
        f"# Bifurcation: N_chamber={info['N_chamber']}, N_throat={info['N_throat']}, "
        f"split_r={info['split_r']*1e3:.2f} mm "
        f"(={info['split_r_ratio']:.2f}·R_t), "
        f"x_split_up={(info['x_split_up'] or 0)*1e3:.2f} mm, "
        f"transition={info['split_transition']*1e3:.2f} mm",
        f"# Coolant:   {config.coolant}, mdot={config.mdot_coolant} kg/s "
        f"(\"auto\" → fuel side), T_in={config.T_coolant_inlet:.1f} K, "
        f"P_in={config.P_coolant_inlet/1e5:.1f} bar",
        "#",
        "# Coordinates: x measured from injector face, positive toward nozzle exit.",
        "# Channels:    N is the (possibly non-integer) local count across the",
        "#              bifurcation transition; floor() for integer at a station.",
        "# Hydraulic D: D_h = 2·w·h / (w + h)  (rectangular channel).",
        "# Areas:       A_one is per-channel cross-section; A_tot = A_one · N.",
        "#",
        f"# {'x[mm]':>8} {'r_in[mm]':>9} {'N':>7} {'w[mm]':>8} {'h[mm]':>8} "
        f"{'land[mm]':>9} {'t_w[mm]':>8} {'D_h[mm]':>8} "
        f"{'A_one[mm^2]':>12} {'A_tot[mm^2]':>12}",
    ]
    body = []
    for x_mm, r_mm, N, w, h, land, t_w, D_h, A_one, A_tot in rows:
        marker = "  <- throat" if np.isclose(x_mm * 1e-3, x_throat) else ""
        body.append(
            f"  {x_mm:8.2f} {r_mm:9.3f} {N:7.2f} {w:8.3f} {h:8.3f} "
            f"{land:9.3f} {t_w:8.3f} {D_h:8.3f} {A_one:12.4f} {A_tot:12.3f}"
            f"{marker}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(header + body) + "\n")
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"  step:    {step_mm} mm (+ throat station forced in)")
    print(f"  x range: 0 .. {L_total*1e3:.2f} mm")


if __name__ == "__main__":
    main()
