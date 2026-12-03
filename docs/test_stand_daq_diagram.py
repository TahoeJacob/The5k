"""Generate a PDF cable block diagram for the rocket engine test stand DAQ.

Three pages:
  1. Cable block diagram (test stand / umbilical / control box)
  2. Cable specification + grounding notes
  3. E-stop / safe-state chain detail
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "/home/jacob/Documents/5kRegenCode/docs/test_stand_daq_diagram.pdf"

# ─── styling ──────────────────────────────────────────────────────────────
C_STAND   = "#fde2d4"   # warm peach — danger side
C_UMBIL   = "#eaeaea"
C_CTRL    = "#d6e9f5"   # cool blue — safe side
C_BOX     = "#ffffff"
C_TEENSY  = "#fff7c4"
C_POWER   = "#f8d7da"   # red-ish for power / E-stop
C_EDGE    = "#222222"
FS_TITLE  = 14
FS_HEAD   = 11
FS_BOX    = 9
FS_SMALL  = 8


def box(ax, x, y, w, h, text, fc=C_BOX, fs=FS_BOX, lw=1.2, weight="normal"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.25",
        linewidth=lw, edgecolor=C_EDGE, facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs, weight=weight)


def zone(ax, x, y, w, h, label, fc):
    patch = patches.Rectangle((x, y), w, h, linewidth=1.5,
                              edgecolor=C_EDGE, facecolor=fc, alpha=0.55)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 0.6, label,
            ha="center", va="center", fontsize=FS_HEAD, weight="bold")


def arrow(ax, xy_from, xy_to, color="#222", lw=1.2, style="->", ls="-"):
    ar = FancyArrowPatch(xy_from, xy_to,
                         arrowstyle=style, mutation_scale=12,
                         linewidth=lw, color=color, linestyle=ls,
                         shrinkA=2, shrinkB=2)
    ax.add_patch(ar)


def label_line(ax, x, y, text, fs=FS_SMALL, color="#444"):
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            color=color, style="italic")


# ─── page 1: block diagram ────────────────────────────────────────────────
def page_block_diagram(pdf):
    fig, ax = plt.subplots(figsize=(16.5, 11.7))  # A3 landscape-ish
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(50, 58.5,
            "Rocket Engine Test Stand — DAQ Cable Block Diagram",
            ha="center", va="center", fontsize=FS_TITLE, weight="bold")
    ax.text(50, 56.7,
            "2.5 kN LOX/RP-1   ·   8 pressure  ·  8 thermocouple  ·  8 valve",
            ha="center", va="center", fontsize=FS_HEAD - 1, color="#555")

    # Zones
    zone(ax,  1, 4, 26, 50, "TEST STAND  (downrange)", C_STAND)
    zone(ax, 28, 4, 20, 50, "UMBILICAL  (~30 m)",       C_UMBIL)
    zone(ax, 49, 4, 50, 50, "CONTROL BOX  (bunker)",    C_CTRL)

    # ── test stand boxes ──
    box(ax,  3, 44, 22, 6,
        "8× Pressure Transducer  (PT-01..08)\n4-20 mA, 2-wire loop-powered",
        fc="#fff")
    box(ax,  3, 35, 22, 6,
        "8× K-type Thermocouple  (TC-01..08)\nexposed or sheathed",
        fc="#fff")
    box(ax,  3, 26, 22, 6,
        "8× Solenoid Valves  (V-01..08)\n24 V DC coil  ·  NC main / NO vent",
        fc="#fff")
    box(ax,  3, 17, 22, 5,
        "Field E-stop  (NC mushroom)",
        fc=C_POWER)
    box(ax,  3,  6, 22, 8,
        "ENGINE + PLUMBING\n(LOX, RP-1, He purge, igniter)",
        fc="#ffe6cf", fs=FS_BOX, weight="bold")

    # ── umbilical labels ──
    label_line(ax, 38, 47, "2-cond shielded  (Belden 9841)")
    label_line(ax, 38, 38, "K-type extension cable\n(yellow jacket — NOT copper)")
    label_line(ax, 38, 29, "18 AWG twin\n(flyback diode at coil)")
    label_line(ax, 38, 19.5, "2-cond NC loop")

    # vertical separator dashed lines for umbilical entry/exit
    for x in (28, 48):
        ax.plot([x, x], [4, 54], color="#888", lw=0.8, linestyle=(0, (4, 3)))

    # ── control box boxes ──
    # signal conditioning column
    box(ax, 50, 44, 14, 6,
        "165 Ω shunt block\n(I→V, 0.66–3.3 V per ch)",
        fc="#fff")
    box(ax, 50, 35, 14, 6,
        "TC terminal strip\n(cold-junction stays at MAX31856)",
        fc="#fff")
    box(ax, 50, 26, 14, 6,
        "8× MOSFET HSD board\n(logic-level gate, flyback)",
        fc="#fff")

    # ADC + TC chip column
    box(ax, 66, 44, 14, 6,
        "ADS1256  (24-bit, 30 kSPS)\n8-ch SPI ADC",
        fc="#fff")
    box(ax, 66, 35, 14, 6,
        "2× PWF MAX31856 (4-ch)\nuniversal TC, SPI",
        fc="#fff")

    # Teensy
    box(ax, 66, 14, 28, 8,
        "TEENSY 4.1\n· SPI bus → ADS1256 + 2× MAX31856\n"
        "· GPIO → MOSFET drivers\n· SD log  +  Ethernet stream",
        fc=C_TEENSY, fs=FS_BOX, weight="bold")

    # Power / E-stop
    box(ax, 50, 14, 14, 8,
        "24 V PSU\n+ E-stop chain\n+ watchdog relay\n→ solenoid bus",
        fc=C_POWER, weight="bold")

    # Laptop
    box(ax, 66,  5, 28, 6,
        "Laptop  ·  Python + InfluxDB + Grafana\n(live UI, sequence runner, post-test export)",
        fc="#fff", weight="bold")

    # ── arrows: stand → conditioning → digitizer ──
    # PT chain
    arrow(ax, (25, 47), (50, 47))            # PT → shunt
    arrow(ax, (64, 47), (66, 47))            # shunt → ADS1256
    # TC chain
    arrow(ax, (25, 38), (50, 38))
    arrow(ax, (64, 38), (66, 38))
    # Valve chain — note reverse direction
    arrow(ax, (50, 29), (25, 29), color="#a14")   # MOSFET → coil
    # E-stop chain
    arrow(ax, (25, 19.5), (50, 19.5), color="#a14", style="-")
    # ADS → Teensy (SPI)
    arrow(ax, (73, 44), (73, 22), style="-", lw=1.0)
    arrow(ax, (73, 35), (73, 22), style="-", lw=1.0)
    label_line(ax, 76, 30, "SPI bus", color="#222")
    # Teensy → MOSFET GPIO
    arrow(ax, (66, 26), (64, 28.5), style="->", lw=1.0)
    label_line(ax, 65.0, 24.5, "GPIO", color="#222")
    # 24 V PSU → MOSFET load side  (switched rail)
    arrow(ax, (57, 22), (57, 26), color="#a14", lw=1.6)
    label_line(ax, 60.5, 24, "switched 24 V", color="#a14")
    # Teensy → Laptop
    arrow(ax, (80, 14), (80, 11), style="->")
    label_line(ax, 84, 12.5, "Ethernet")

    # legend
    legend_x, legend_y = 1.5, 1.0
    ax.text(legend_x, legend_y + 1.7, "Legend", fontsize=FS_SMALL,
            weight="bold")
    ax.plot([legend_x, legend_x + 2], [legend_y + 0.9, legend_y + 0.9],
            color="#222", lw=1.2)
    ax.text(legend_x + 2.4, legend_y + 0.9, "signal / data",
            fontsize=FS_SMALL, va="center")
    ax.plot([legend_x + 18, legend_x + 20], [legend_y + 0.9, legend_y + 0.9],
            color="#a14", lw=1.6)
    ax.text(legend_x + 20.4, legend_y + 0.9, "switched 24 V / E-stop chain",
            fontsize=FS_SMALL, va="center")

    ax.text(99, 0.7, "v1 · 2026-06-01",
            ha="right", va="center", fontsize=FS_SMALL, color="#888")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─── page 2: cable spec + grounding ───────────────────────────────────────
def page_cable_spec(pdf):
    fig, ax = plt.subplots(figsize=(8.27, 11.69))  # A4 portrait
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 140)
    ax.axis("off")

    ax.text(50, 136, "Cable Specification & Grounding",
            ha="center", fontsize=FS_TITLE, weight="bold")

    # Cable table — text pre-wrapped with \n so it fits the column
    header = ["Link", "Cable", "AWG", "Cond.", "Notes"]
    rows = [
        ["PT → bunker",
         "Belden 9841 / 9842\n(2-pair shielded)",
         "22", "2 + shield",
         "Loop-powered.\nShield drain to bunker GND only."],
        ["TC → bunker",
         "K-type extension cable,\nshielded (yellow jacket)",
         "24", "2 + shield",
         "MUST be TC-grade alloy.\nYellow = +, red = – (US/IEC).\nRun all the way to MAX31856."],
        ["Valve coil\n← bunker",
         "Generic shielded twin",
         "18", "2 + shield",
         "1N4007 flyback across coil\nat the coil end.\nSeparate conduit from signal."],
        ["E-stop loop",
         "Generic instrumentation cable",
         "20", "2",
         "Normally-closed contacts.\nFail-safe: break = trip."],
        ["Umbilical\nconnector",
         "M16/M23 mil-circular\n(Amphenol PT or AliExpress)",
         "—", "≥30 pin",
         "One mateable connector\nper zone.  Spare pins =\nfuture channels."],
        ["SPI internal",
         "Ribbon or pre-crimped Dupont",
         "28", "≥7",
         "Keep ADS1256 + MAX31856\nwithin 100 mm of Teensy."],
    ]

    # column x positions  (widened Cable + Cond, slimmer Notes)
    cx = [3,  15, 39, 47, 62]
    cw = [12, 24,  8, 15, 35]
    y0 = 128
    rh = 11   # taller rows for 2–3 line cells
    # header row
    for i, h in enumerate(header):
        patch = patches.Rectangle((cx[i], y0), cw[i], 7,
                                  facecolor="#d6e9f5", edgecolor=C_EDGE,
                                  linewidth=0.8)
        ax.add_patch(patch)
        ax.text(cx[i] + cw[i] / 2, y0 + 3.5, h,
                ha="center", va="center", fontsize=FS_BOX, weight="bold")
    # body rows — first row sits flush under the header
    for r, row in enumerate(rows):
        y_top = y0 - r * rh
        for i, cell in enumerate(row):
            patch = patches.Rectangle((cx[i], y_top - rh), cw[i], rh,
                                      facecolor="#fff", edgecolor=C_EDGE,
                                      linewidth=0.5)
            ax.add_patch(patch)
            ax.text(cx[i] + 0.6, y_top - rh / 2, cell,
                    ha="left", va="center", fontsize=FS_SMALL - 1.0)

    # Grounding notes — body bottom is y0 - len(rows)*rh
    g_y = y0 - len(rows) * rh - 6
    ax.text(3, g_y, "Grounding — single-point star", fontsize=FS_HEAD,
            weight="bold")
    grounding = [
        "• ONE star ground bolt in the control box.  PSU GND, Teensy GND, ADS1256 AGND,",
        "  MAX31856 GND and all shield drains land on the same bolt.",
        "• Shields terminate at the BUNKER end only.  Float them at the sensor end.",
        "  Earthing both ends creates a ground loop through the test-stand chassis;",
        "  on a 30 m run this dumps 50 Hz hum onto every PT trace.",
        "• Stand chassis is bonded to safety earth (so a shorted heater can’t electrify",
        "  the frame), but NOT to signal ground.  Two separate bonds.",
        "• Cold junction lives at the MAX31856 chip — do NOT transition K-type extension",
        "  wire to copper at a terminal strip mid-cable.  Yellow jacket all the way in.",
        "• Run signal conduit ≥100 mm from valve-power conduit.  Coil switching otherwise",
        "  injects spikes into PT/TC lines that look exactly like real events.",
    ]
    for i, line in enumerate(grounding):
        ax.text(3, g_y - 4 - i * 3, line, fontsize=FS_SMALL)

    # Connector strategy
    c_y = g_y - 4 - len(grounding) * 3 - 4
    ax.text(3, c_y, "Connector strategy", fontsize=FS_HEAD, weight="bold")
    connector = [
        "• One large multi-pin circular connector per signal class at the umbilical/stand",
        "  interface.  Means the umbilical can be rolled up and the stand torn down",
        "  without disturbing DAQ wiring.",
        "• Cheapest decent: M16/M23 industrial from AliExpress (~$15/pair, 19-pin).",
        "• Step up: Amphenol PT-series if you expect >50 mate cycles.",
        "• Always allocate ≥20% spare pins for future channels.",
    ]
    for i, line in enumerate(connector):
        ax.text(3, c_y - 4 - i * 3, line, fontsize=FS_SMALL)

    ax.text(99, 1, "page 2 / 3", ha="right", fontsize=FS_SMALL, color="#888")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ─── page 3: E-stop / safe-state chain ────────────────────────────────────
def page_estop(pdf):
    fig, ax = plt.subplots(figsize=(11.69, 8.27))  # A4 landscape
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(50, 67, "E-stop & Safe-State Chain",
            ha="center", fontsize=FS_TITLE, weight="bold")
    ax.text(50, 64.5,
            "Hardware-enforced.  No firmware path can hold a valve open against this.",
            ha="center", fontsize=FS_HEAD - 1, color="#555")

    # 24 V PSU
    box(ax, 3, 50, 14, 8, "24 V PSU\n(bench)", fc=C_POWER, weight="bold")

    # series E-stop chain
    box(ax, 21, 50, 12, 8, "Bunker\nE-stop (NC)", fc="#fff")
    box(ax, 37, 50, 12, 8, "Field\nE-stop (NC)", fc="#fff")
    box(ax, 53, 50, 14, 8,
        "Watchdog relay\n(Teensy heartbeat,\n500 ms timeout)",
        fc="#fff")
    box(ax, 71, 50, 14, 8, "Igniter arm key\n(NC, separate rail)", fc="#fff")

    # Buses
    box(ax, 12, 32, 26, 8,
        "MAIN BUS  (switched 24 V)\nfeeds NC valves → fail CLOSED",
        fc="#fde2d4", weight="bold")
    box(ax, 44, 32, 26, 8,
        "VENT BUS  (switched 24 V)\nfeeds NO valves → fail OPEN",
        fc="#d6e9f5", weight="bold")
    box(ax, 76, 32, 18, 8,
        "IGNITER BUS\nseparate, arm-key gated",
        fc=C_POWER, weight="bold")

    # Loads
    box(ax, 8, 14, 14, 8,
        "LOX main valve\nFuel main valve\n(NC)", fc="#fff")
    box(ax, 24, 14, 14, 8,
        "He purge\n(NC)", fc="#fff")
    box(ax, 44, 14, 14, 8,
        "LOX vent\nFuel vent\n(NO)", fc="#fff")
    box(ax, 60, 14, 14, 8,
        "Drain / dump\n(NO)", fc="#fff")
    box(ax, 78, 14, 14, 8,
        "Igniter\nsquib / spark", fc="#fff")

    # MOSFET note
    box(ax, 12, 2, 80, 8,
        "MOSFET drivers sit on the LOAD side of the bus.\n"
        "Teensy GPIO commands the gate, but if the bus is dead the drain has no path.\n"
        "Firmware crash, lost USB, ground bounce → none can override the chain.",
        fc="#fff7c4", fs=FS_BOX)

    # arrows along chain
    for x1, x2 in [(17, 21), (33, 37), (49, 53), (67, 71)]:
        arrow(ax, (x1, 54), (x2, 54), color="#a14", lw=1.6)
    # chain → buses
    arrow(ax, (85, 50), (85, 40), color="#a14", lw=1.6)
    arrow(ax, (60, 50), (60, 40), color="#a14", lw=1.6)
    arrow(ax, (30, 50), (30, 40), color="#a14", lw=1.6)
    # buses → loads
    arrow(ax, (20, 32), (15, 22), color="#a14", lw=1.2)
    arrow(ax, (30, 32), (31, 22), color="#a14", lw=1.2)
    arrow(ax, (52, 32), (51, 22), color="#a14", lw=1.2)
    arrow(ax, (62, 32), (67, 22), color="#a14", lw=1.2)
    arrow(ax, (85, 32), (85, 22), color="#a14", lw=1.2)

    # Side note: NC vs NO logic
    note = (
        "Valve-state logic\n"
        "──────────────────\n"
        "Main / propellant valves   NC, energise-to-open\n"
        "Vent / dump valves         NO, energise-to-close\n"
        "Loss of bus power ⇒ propellants stop, tanks vent."
    )
    box(ax, 3, 41, 30, 7, note, fc="#fff", fs=FS_SMALL)

    ax.text(99, 0.5, "page 3 / 3", ha="right", fontsize=FS_SMALL, color="#888")

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def main():
    with PdfPages(OUT) as pdf:
        page_block_diagram(pdf)
        page_cable_spec(pdf)
        page_estop(pdf)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
