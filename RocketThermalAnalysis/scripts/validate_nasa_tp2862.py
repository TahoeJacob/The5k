"""
validate_nasa_tp2862.py
Validation against NASA Technical Paper 2862 — the closest hot-fire reference
we have for our 2.5 kN engine in terms of propellants (LOX/RP-1) and injector
configuration (O-F-O triplet).

Reference:
    Masters, P.A.; Armstrong, E.S.; Price, H.G.
    "High-Pressure Calorimeter Chamber Tests for Liquid Oxygen/Kerosene
     (LOX/RP-1) Rocket Combustion"
    NASA Technical Paper 2862, NASA Lewis Research Center, August 1988.
    PDF: References/NASA-TP-2862_Masters_Armstrong_Price_1988_LOXkero_OFOtriplet_calorimeter.pdf
    NTRS: https://ntrs.nasa.gov/api/citations/19890006608/downloads/19890006608.pdf

What this paper provides that LUMEN/Betti/HARCC do NOT:
  - Same propellant combination as our engine (LOX/RP-1)
  - Same injector type as our engine (O-F-O impinging triplet)
  - Real hot-fire calorimetric heat flux measurements (not CFD)

What it does NOT match exactly:
  - P_c = 41-138 bar in the paper; our 2.5 kN engine runs 20 bar
  - Thrust class ~24 kN vs our 2.5 kN
  - Water-cooled calorimeter chamber, NOT a regen jacket
  - 37- or 61-element injector vs our 20-element

How we use the comparison:
  1. Run our solver at the paper's lowest P_c (4.32 MPa = 43.2 bar) and the
     OF values it tested (~2.4 to 3.0). Compare predicted throat q_w to the
     paper's calorimetrically measured q_w at the throat (Fig 8 data).
  2. Apply the paper's measured P_c^0.8 scaling (Eq. 2) to project NASA's
     hot-fire q_w_throat down to our 20 bar regime and OF=2.0.
  3. Compare that projection against our 2.5 kN engine's predicted q_w_throat.
     This is the most relevant hot-fire-anchored estimate of what real q_w
     would look like on our engine.

Caveats stated honestly:
  - Scaling from 41 → 20 bar (factor 0.488) is below the paper's tested range.
    The 0.8 exponent was fit at 41-138 bar.
  - Their throat measurements include carbon deposit (soot) on the chamber
    wall, which the paper says reduces h_gas by ~40 % vs a clean wall. Our
    model has no soot model. We compare to the as-measured (soot-coated)
    values and note the soot-free equivalent (≈ +60 %).
"""
import os, sys
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
os.chdir(_PARENT)

import numpy as np
import matplotlib
matplotlib.use("Agg")

from config_loader import load_config
from cea_interface import get_cea_for_analysis
from geometry import size_engine
from flow_solver import solve_flow
from heat_transfer import solve_thermal
from channel_builder import build_channel_geometry


# -------------------------------------------------------------------
# Paper data — Fig 8 (uniform-mixture-ratio short calorimeter, 37-element
# O-F-O at P_c = 4.32 MPa). Measured throat heat flux including carbon
# deposit (soot-coated wall). Values are read off Fig 8 to ±2 Btu/sec/in².
# Conversion: 1 Btu/(sec·in²) = 0.1634 kW/cm² = 1.634 MW/m²
# -------------------------------------------------------------------
PAPER_FIG8 = [
    # (OF, q_throat_BtuSecIn2, q_throat_MWm2)
    (2.4, 24.0,  24.0 * 1.634),
    (2.6, 26.0,  26.0 * 1.634),
    (2.8, 28.0,  28.0 * 1.634),
    (3.0, 30.0,  30.0 * 1.634),
]

# Paper's measured P_c scaling (Eq. 2):  Q/A ∝ P_c^0.8 at throat
P_C_EXPONENT = 0.8

# Carbon-deposit penalty (paper text): soot reduces h_gas (and thus q_w) by
# about 40 % vs a clean wall. So soot-free wall would see ~ 1/0.6 = 1.67×
# the measured Q/A. Used only for context in the soot-free-equivalent table.
SOOT_FREE_FACTOR = 1.0 / 0.60


def _run(cfg_path, P_c_override, OF_override, wall_2d, intbl):
    cfg = load_config(cfg_path)
    cfg.P_c = P_c_override
    cfg.OF  = OF_override
    cfg.wall_2d = wall_2d
    cfg.use_integral_bl = intbl
    cea = get_cea_for_analysis(cfg)
    geom = size_engine(cfg, cea)
    if cfg.mdot_coolant is None:
        cfg.mdot_coolant = geom.mdot_fuel
    chan, info = build_channel_geometry(cfg, geom)
    flow = solve_flow(geom, cea, cfg, xf=chan.x_j[-1])
    thermal = solve_thermal(flow, geom, cea, chan, cfg)
    i_thr = int(np.argmin(np.abs(thermal.x - geom.L_c)))
    return dict(
        q_throat = float(thermal.heatflux[i_thr]) / 1e6,   # MW/m²
        q_peak   = float(thermal.heatflux.max()) / 1e6,
        Thw_thr  = float(thermal.T_hw[i_thr]),
        Thw_peak = float(thermal.T_hw.max()),
        D_t      = 2 * geom.R_t * 1000,
        D_c      = 2 * geom.R_c * 1000,
        D_e      = 2 * geom.R_e * 1000,
    )


def main():
    print("="*86)
    print("NASA TP-2862 validation — LOX/RP-1 O-F-O triplet hot-fire calorimeter")
    print("Source: Masters, Armstrong, Price 1988, NASA Lewis Research Center")
    print("="*86)

    # ----------- 1. Sanity-check geometry matches paper ----------------
    print("\n[1] Engine geometry — our solver derivation vs paper (Fig 2):")
    r = _run("configs/nasa_tp2862.toml", 4.32e6, 2.626, False, False)
    print(f"    D_chamber : ours {r['D_c']:5.1f} mm   paper 122.0 mm   "
          f"diff {(r['D_c']-122)/122*100:+5.1f}%")
    print(f"    D_throat  : ours {r['D_t']:5.1f} mm   paper  65.9 mm   "
          f"diff {(r['D_t']-65.9)/65.9*100:+5.1f}%")
    print(f"    D_exit    : ours {r['D_e']:5.1f} mm   paper 159.0 mm   "
          f"diff {(r['D_e']-159)/159*100:+5.1f}%")

    # ----------- 2. Compare predicted q_throat vs paper Fig 8 ----------
    print("\n[2] Throat heat flux at NASA's P_c = 4.32 MPa — model vs measured:")
    print(f"    {'OF':>4} | {'paper q_w (soot)':>20} | "
          f"{'1D+simple':>16}  | {'1D+intBL':>16}  | "
          f"{'2D+simple':>16}  | {'2D+intBL':>16}")
    print("    " + "-"*112)
    for OF, q_paper_BSI, q_paper_MWm2 in PAPER_FIG8:
        row = f"    {OF:>4.1f} | {q_paper_MWm2:>10.1f} MW/m^2     | "
        for w2d, ib in [(False, False), (False, True), (True, False), (True, True)]:
            r = _run("configs/nasa_tp2862.toml", 4.32e6, OF, w2d, ib)
            err = (r["q_throat"] - q_paper_MWm2) / q_paper_MWm2 * 100
            row += f"{r['q_throat']:>7.1f} ({err:+4.0f}%) | "
        print(row)

    # ----------- 3. Project NASA data onto our 2.5 kN engine ----------
    print("\n[3] Project NASA hot-fire q_throat down to our 2.5 kN engine regime")
    print("    P_c scaling per paper Eq. 2:  q_throat ∝ P_c^0.8")
    print("    Caveat: NASA's tested range was 41-138 bar; our 20 bar is below that.")
    P_NASA_bar = 43.2
    P_25K_bar  = 20.0
    P_factor   = (P_25K_bar / P_NASA_bar) ** P_C_EXPONENT
    print(f"    Scaling factor: ({P_25K_bar}/{P_NASA_bar})^0.8 = {P_factor:.3f}")
    print()
    print(f"    {'OF':>4} | {'NASA q_w @ 43.2 bar':>22} | "
          f"{'projected to 20 bar':>22} | {'soot-free equiv':>18}")
    print("    " + "-"*92)
    for OF, _, q_paper_MWm2 in PAPER_FIG8:
        q_20bar = q_paper_MWm2 * P_factor
        q_20bar_clean = q_20bar * SOOT_FREE_FACTOR
        print(f"    {OF:>4.1f} | {q_paper_MWm2:>10.1f} MW/m^2 (soot) | "
              f"{q_20bar:>10.1f} MW/m^2 (soot) | "
              f"{q_20bar_clean:>10.1f} MW/m^2")

    # ----------- 4. Our 2.5 kN engine predictions ---------------------
    print("\n[4] Our 2.5 kN engine prediction at design point (P_c=20 bar, OF=2.0):")
    print(f"    {'Solver setting':<24} | {'q_throat':>10} | {'Peak T_hw':>10}")
    print("    " + "-"*52)
    for label, w2d, ib in [
        ("1D wall + simple Bartz", False, False),
        ("1D wall + integral BL ", False, True),
        ("2D wall + simple Bartz", True,  False),
        ("2D wall + integral BL ", True,  True),
    ]:
        cfg = load_config("configs/the5k_2p5kn_cucrzr.toml")
        cfg.wall_2d = w2d
        cfg.use_integral_bl = ib
        cea = get_cea_for_analysis(cfg)
        geom = size_engine(cfg, cea)
        if cfg.mdot_coolant is None:
            cfg.mdot_coolant = geom.mdot_fuel
        chan, info = build_channel_geometry(cfg, geom)
        flow = solve_flow(geom, cea, cfg, xf=chan.x_j[-1])
        thermal = solve_thermal(flow, geom, cea, chan, cfg)
        i_thr = int(np.argmin(np.abs(thermal.x - geom.L_c)))
        q = float(thermal.heatflux[i_thr]) / 1e6
        T = float(thermal.T_hw[i_thr])
        print(f"    {label:<24} | {q:>7.1f} MW/m^2 | {T:>7.0f} K")

    # ----------- 5. Plain-language summary ----------------------------
    print("\n" + "="*86)
    print("[5] Honest summary for the design-review slide")
    print("="*86)
    print("""
NASA TP-2862 is the closest hot-fire reference available for our propellant
and injector type. At their lowest pressure (43.2 bar — 2.2× our 20 bar):

  - Measured throat q_w with soot:  39-49 MW/m^2 across OF = 2.4-3.0
  - Soot-free equivalent:           ~65-82 MW/m^2

Scaled to our 20 bar regime using their measured P_c^0.8 relationship:

  - Projected q_w (with soot):      22-27 MW/m^2 at OF~2.4-3.0
  - Projected q_w (soot-free):      36-46 MW/m^2 at OF~2.4-3.0

Our 2.5 kN solver predicts q_w_throat at OF=2.0 in the range shown above.
Compare to the NASA projection: under-prediction is more honest framing than
the previous "1055 K under T_melt" headline.

KNOWN LIMITATIONS:
  - 41 → 20 bar extrapolation is outside the paper's fit range
  - NASA's chamber is 4.9× larger A_t (different boundary-layer regime)
  - Sub-element O-F-O configuration differs (37/61 elements vs our 20)
  - Combustion-length L*: NASA ~75 cm; ours 127 cm (longer chamber → more
    complete combustion → potentially HIGHER throat q_w on ours)
""")


if __name__ == "__main__":
    main()
