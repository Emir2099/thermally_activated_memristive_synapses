#!/usr/bin/env python3
"""Figures 1 to 4 for the energy-retention-precision manuscript (Physical Review Applied).

Run:  python make_figures.py          writes fig1.pdf ... fig4.pdf (vector, TrueType text) and fig1.png ... fig4.png (300 dpi)
Every plotted number comes from fig_data.py, which loads the exact functions of check_framework.py and the output
of mc_prop2.py (mc_data.json) and asserts them against the values quoted in the text.
fig_data.py is rerun automatically when fig_data.json is missing or older than check_framework.py, mc_data.json or fig_data.py.

Color: Okabe-Ito blue, vermillion and green (validated for color-vision deficiency and contrast on white).
In Figures 2 and 3 the color is the number of active defects N_act (green 1, blue 100, vermillion 1000); line style,
marker shape and marker size carry every other distinction, so no figure depends on color alone.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter, NullLocator

import fig_data

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"
INK, MUTED, GRID, SHADE = "#1a1a1a", "#555555", "#dddddd", "#ececec"
LIGHTBLUE = "#e7f1f8"
NCOL = {1: GREEN, 100: BLUE, 1000: VERM}
DASH = (0, (5, 2))
DOT = (0, (1, 2))

W2 = 7.0          # double-column width in inches (17.8 cm)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "mathtext.sf": "Liberation Sans", "mathtext.cal": "Liberation Sans:italic",
    "mathtext.fallback": "stixsans",
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.8, "ytick.minor.size": 1.8, "lines.linewidth": 1.2, "lines.markersize": 4,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 100,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def panel_label(ax, s, dx=-0.0, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")


def plain_log(ax, which="both"):
    """Log axes with decade ticks only: no minor tick labels and no minor grid."""
    for name in (("x", "y") if which == "both" else (which,)):
        axis = getattr(ax, f"{name}axis")
        axis.set_minor_formatter(NullFormatter())
    ax.grid(which="minor", visible=False)


def save(fig, name):
    fig.savefig(os.path.join(HERE, f"{name}.pdf"), bbox_inches=None)
    fig.savefig(os.path.join(HERE, f"{name}.png"), dpi=300, bbox_inches=None)
    plt.close(fig)
    print(f"wrote {name}.pdf and {name}.png")


WHITE = dict(boxstyle="square,pad=0.15", fc="white", ec="none")


# ============================================================================================================ Figure 1
def fig1(D):
    d = D["fig1"]
    mv = D["consts"]["MVCM_PER_X"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 3.3), gridspec_kw=dict(wspace=0.40, left=0.095, right=0.985, top=0.80, bottom=0.14))
    x = np.array(d["x"])
    f1, f2 = np.array(d["f1"]), np.array(d["f2"])
    # (a) ------------------------------------------------------------------------------------------------
    a.set_xscale("log"), a.set_yscale("log")
    a.axvspan(20.0, 100.0, color=SHADE, lw=0, zorder=0)
    a.plot(x, f1, color=BLUE, lw=1.5, label=r"$f_1=R\,x/h(x)$ (retention)", zorder=3)
    a.plot(x, f2, color=VERM, lw=1.5, ls=DASH, label=r"$f_2=x\coth(x/2)/\varepsilon^2$ (precision)", zorder=3)
    a.axhline(d["two_over_eps2"], color=MUTED, lw=1.0, ls=":", zorder=1, label=r"$2/\varepsilon^2$: limit of the bound for $\mu_{\max}\to\infty$")
    for xc, fc in zip(d["caps"], d["f1_caps"]):
        a.axvline(xc, color=MUTED, lw=0.6, ls="--", zorder=1)
        a.plot([xc], [fc], "o", color=BLUE, ms=4, mec="white", mew=0.6, zorder=4)
    xs_, Es = d["x_star"], d["E_star"]
    a.plot([xs_], [Es], "o", color=INK, ms=5, mec="white", mew=0.7, zorder=5)
    a.text(23.0, 3e17, "unreachable with\n$x\\leq20$ (8.6 MV/cm)", fontsize=7, color=MUTED, va="top", ha="left")
    a.annotate(rf"$x^*={xs_:.1f}$ ({xs_ * mv:.1f} MV/cm)" + "\n" + rf"$E={Es / 1e3:.2f}\times10^3\,k_BT_0={d['E_star_aJ']:.1f}$ aJ",
               xy=(xs_, Es), xytext=(100, 12), fontsize=7, ha="right", va="center", bbox=WHITE, zorder=7,
               arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=2, shrinkB=3))
    a.set_xlim(0.1, 100), a.set_ylim(1, 1e18)
    a.spines["bottom"].set_zorder(10)
    a.set_yticks([1e2, 1e5, 1e8, 1e11, 1e14, 1e17])
    a.set_xlabel(r"bias $x=qEd/k_BT_0$"), a.set_ylabel(r"ionic work per write ($k_BT_0$)")
    leg = a.legend(loc="center left", bbox_to_anchor=(0.0, 0.47), handlelength=2.0, borderaxespad=0.2, labelspacing=0.3,
                   frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=7)
    leg.set_zorder(6)
    a.text(0.13, 5e4, r"$\alpha=0.5$, $\varepsilon=0.1$, $\eta=0.5$" + "\n" + r"$\tau_w=10$ ns, 10-yr retention", fontsize=7, color=MUTED, va="center", ha="left", bbox=WHITE, zorder=6)
    plain_log(a)
    sec = a.secondary_xaxis("top")
    sec.set_xticks(d["caps"])
    sec.set_xticklabels([f"{c:g}\n{c * mv:.1f}" for c in d["caps"]])
    sec.xaxis.set_minor_locator(NullLocator())
    sec.tick_params(labelsize=7, length=2.5, pad=1.5)
    a.text(-0.025, 1.09, r"$x_{\max}$", transform=a.transAxes, fontsize=7, ha="right", va="center")
    a.text(-0.025, 1.035, "MV/cm", transform=a.transAxes, fontsize=7, ha="right", va="center")
    panel_label(a, "(a)", dx=-0.21, dy=1.18)
    # (b) ------------------------------------------------------------------------------------------------
    xm = np.array(d["xm"])
    b10, b1 = np.array(d["bnd10"]), np.array(d["bnd1"])
    b.set_yscale("log")
    b.fill_between(xm, b10, 1e18, color=LIGHTBLUE, lw=0, zorder=0)
    b.fill_between(xm, 1e1, b10, color=SHADE, lw=0, zorder=0)
    b.plot(xm, b10, color=INK, lw=1.5, label=r"$\tau_w=10$ ns", zorder=3)
    b.plot(xm, b1, color=INK, lw=1.3, ls=DASH, label=r"$\tau_w=1$ ns", zorder=3)
    b.add_patch(Rectangle((1, 1e1), 19, 1e3 - 1e1, fill=False, ec=BLUE, lw=1.5, zorder=5))
    b.text(21.5, 3e1, "← nanoscale box: $\\mu_{\\max}\\leq10^3$, $x_{\\max}\\leq20$", fontsize=6.8, ha="left", va="center", color=INK)
    for xc in (2.32, 20.0):
        top = max(np.interp(xc, xm, b10), 1e3)
        b.annotate("", xy=(xc, top), xytext=(xc, 1e3), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.7, shrinkA=0, shrinkB=0), zorder=4)
    b.text(11, 1e8, "10 to 14\norders of\nmagnitude", fontsize=7, ha="center", va="center", bbox=WHITE)
    b.plot([d["x_need10"]], [1e3], "o", color=VERM, ms=5.2, mec="white", mew=0.7, zorder=6)
    b.plot([d["x_need1"]], [1e3], "s", color=VERM, ms=4.2, mec="white", mew=0.7, zorder=6)
    b.annotate(rf"$x_{{\max}}={d['x_need10']:.1f}$" + "\n" + rf"({d['x_need10'] * mv:.1f} MV/cm)" + "\n" + r"needed at $\mu_{\max}=10^3$",
               xy=(d["x_need10"], 1e3), xytext=(79.5, 3e9), fontsize=7, ha="right", va="center",
               arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=2, shrinkB=3))
    b.text(36, 1e5, "infeasible", fontsize=7.5, color=MUTED, ha="center", va="center")
    b.text(58, 3e13, "feasible", fontsize=7.5, color=INK, ha="center", va="center")
    b.axhline(1e3, color=MUTED, lw=0.6, ls=":", zorder=1)
    b.set_xlim(1, 80), b.set_ylim(1e1, 1e18)
    b.set_yticks([1e1, 1e4, 1e7, 1e10, 1e13, 1e16])
    b.set_xlabel(r"field cap $x_{\max}$"), b.set_ylabel(r"cap on net hops per write, $\mu_{\max}$")
    b.legend(loc="upper right", handlelength=2.0, borderaxespad=0.2, labelspacing=0.3, title=r"boundary $\max\{\ell_P,\ell_R\}$", title_fontsize=7, fontsize=7)
    plain_log(b)
    sec = b.secondary_xaxis("top", functions=(lambda v: v * mv, lambda v: v / mv))
    sec.set_xlabel("field (MV/cm)", fontsize=7.5, labelpad=2)
    sec.tick_params(labelsize=7, length=2.5, pad=1.5)
    panel_label(b, "(b)", dx=-0.23, dy=1.18)
    save(fig, "fig1")


# ============================================================================================================ Figure 2
def fig2(D):
    fig = plt.figure(figsize=(W2, 5.6))
    top = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.945, bottom=0.465, wspace=0.28)
    a, b = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])
    # (a) -------------------------------------------------------------------------------------------------
    d = D["fig2a"]
    tw = np.array(d["tau_w"]) * 1e9
    styles = {2.32: ("-", 1.3), 10.0: (DASH, 1.3), 20.0: ((0, (1, 1.4)), 1.6)}
    a.set_xscale("log")
    t3 = d["three_tau_th"] * 1e9
    a.axvspan(tw[0] / 1.5, t3, color=SHADE, lw=0, zorder=0)
    a.axvline(t3, color=MUTED, lw=0.7, zorder=1)
    a.text(t3 * 1.1, 3540, r"$3\tau_{\mathrm{th}}=61$ ps", fontsize=6.8, color=MUTED, va="top")
    a.text(0.0074, 470, r"$\tau_w<3\tau_{\mathrm{th}}$", fontsize=6.8, color=MUTED, va="bottom", ha="left")
    for N in (100, 1000):
        for x0, (ls, lw) in styles.items():
            a.plot(tw, np.array(d["curves"][f"{N}_{x0}"], dtype=float), color=NCOL[N], ls=ls, lw=lw)
    for T, lab, xl in ((600, r"$2T_0=600$ K", 7.0), (2000, "2000 K", 98), (2500, "2500 K", 98)):
        a.axhline(T, color=INK, lw=0.6, ls=DOT, zorder=1)
        a.text(xl, T + 25, lab, fontsize=6.8, ha="right", va="bottom", color=INK)
    a.set_xlim(tw[0] / 1.5, 100), a.set_ylim(400, 3600)
    a.set_xlabel(r"write pulse length $\tau_w$ (ns)"), a.set_ylabel(r"write temperature $T_w$ (K)")
    a.set_xticks([0.01, 0.1, 1, 10, 100]), a.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    plain_log(a)
    h1 = [Line2D([], [], color=NCOL[100], lw=1.4, label=r"$N_{\mathrm{act}}=100$"), Line2D([], [], color=NCOL[1000], lw=1.4, label=r"$N_{\mathrm{act}}=1000$")]
    h2 = [Line2D([], [], color=MUTED, ls=styles[x0][0], lw=styles[x0][1], label=rf"$x_0={x0:g}$") for x0 in (2.32, 10.0, 20.0)]
    leg1 = a.legend(handles=h1, loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.8, borderaxespad=0.1, labelspacing=0.25)
    a.add_artist(leg1)
    a.legend(handles=h2, loc="upper right", bbox_to_anchor=(0.69, 1.0), handlelength=2.2, borderaxespad=0.1, labelspacing=0.25)
    panel_label(a, "(a)")
    a.text(0.11, 1.03, r"$\varepsilon=0.1$, $\eta=0.5$, 10-yr retention, $G_{\mathrm{th}}=5\times10^{-8}$ W/K", transform=a.transAxes, fontsize=7, va="bottom", ha="left")
    # (b) -------------------------------------------------------------------------------------------------
    d = D["fig2b"]
    b.set_xscale("log"), b.set_yscale("log")
    for key, s in d["sweep"].items():
        N, tws = key.split("_")
        N = int(N)
        # N_act = 100 is drawn thick underneath and N_act = 1000 thin on top: the two lines nearly coincide
        b.plot(s["P"], s["E"], color=NCOL[N], ls="-", lw=3.0 if N == 100 else 1.1, zorder=3 if N == 100 else 4, solid_capstyle="butt")
        Ea, Pa = s["anchors"]["9e-08"]
        b.plot([Pa], [Ea], "D", color=NCOL[N], ms=5.0 if N == 100 else 3.4, mec="white", mew=0.6, zorder=6)
        if tws == "1ns":
            Ek, Pk = s["anchors"]["1e-08"]
            b.plot([Pk], [Ek], "o", ms=7.5, mfc="none", mec=INK, mew=0.9, zorder=7)
    b.axvline(d["P_ref_uW"], ymin=0.23, color=MUTED, lw=0.7, ls=DOT, zorder=1)
    b.text(d["P_ref_uW"] / 1.07, 2900, r"100 $\mu$W (modeled)", fontsize=6.8, color=MUTED, va="top", ha="right")
    b.text(11, 420, r"$\tau_w=10$ ns", fontsize=7.2, ha="left", va="center")
    b.text(11, 42, r"$\tau_w=1$ ns", fontsize=7.2, ha="left", va="center")
    b.set_xlim(5, 260), b.set_ylim(1, 3000)
    b.set_xlabel(r"heating power $P=G_{\mathrm{th}}(T_w-T_0)$ ($\mu$W)"), b.set_ylabel(r"thermal bill $E_{\mathrm{th}}$ (fJ)")
    b.set_xticks([10, 30, 100, 250]), b.set_xticklabels(["10", "30", "100", "250"])
    b.set_yticks([1, 10, 100, 1000]), b.set_yticklabels(["1", "10", "100", "1000"])
    plain_log(b)
    hh = [Line2D([], [], color=NCOL[100], lw=3.0, label=r"$N_{\mathrm{act}}=100$ (thick)"), Line2D([], [], color=NCOL[1000], lw=1.1, label=r"$N_{\mathrm{act}}=1000$ (thin, on top)"),
          Line2D([], [], color=MUTED, marker="D", ls="", ms=4.2, label=r"$G_{\mathrm{th}}=9\times10^{-8}$ W/K"),
          Line2D([], [], color=INK, marker="o", mfc="none", ls="", ms=6.5, label=r"$k=9.8$ cells")]
    b.legend(handles=hh, loc="upper left", handlelength=1.8, borderaxespad=0.1, labelspacing=0.3, fontsize=6.8)
    panel_label(b, "(b)")
    b.text(0.11, 1.03, r"$x_0=10$; $T_w$ does not depend on $G_{\mathrm{th}}$", transform=b.transAxes, fontsize=7, va="bottom", ha="left")
    # (c) three sub-panels ---------------------------------------------------------------------------------
    rows = D["fig2c"]["rows"]
    k = np.array([r["k"] for r in rows])
    bot = fig.add_gridspec(1, 3, left=0.095, right=0.985, top=0.325, bottom=0.085, wspace=0.40)
    c1, c2, c3 = (fig.add_subplot(bot[0, i]) for i in range(3))
    for ax in (c1, c2, c3):
        ax.set_xscale("log")
        ax.set_xlim(1, 50)
        ax.set_xticks([1, 2, 5, 10, 20, 50]), ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
        ax.set_xlabel(r"$k=\tau_w/\tau_{\mathrm{th}}$")
        plain_log(ax)
    c1.plot(k, [r["mu_tr"] for r in rows], color=BLUE, lw=1.5, label="exact")
    c1.plot(k, [r["bare"] for r in rows], color=MUTED, lw=1.3, ls=DASH, label=r"$(k-\mathrm{lag})/k$, bare")
    c1.axhline(1.0, color=MUTED, lw=0.5)
    c1.set_ylim(-0.25, 1.05)
    c1.text(49, -0.2, "estimate is −1.00\nat $k=1$ (off scale)", fontsize=6.6, color=MUTED, va="bottom", ha="right")
    c1.set_ylabel(r"$\mu_{\mathrm{tr}}/\mu$")
    c1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.20), handlelength=1.8, borderaxespad=0.1, labelspacing=0.25, fontsize=6.6)
    c2.plot(k, [r["overshoot"] for r in rows], color=BLUE, lw=1.5)
    c2.axhline(1.0, color=MUTED, lw=0.5)
    c2.set_ylim(0.95, 1.55)
    c2.set_ylabel(r"$(T_{\mathrm{peak}}-T_0)/(T_w-T_0)$")
    c2.text(49, 1.52, "pulse that restores $\\mu$", fontsize=6.8, color=MUTED, va="top", ha="right")
    c3.set_yscale("log")
    r1, r50 = rows[0], rows[-1]
    c3.plot(k, [r["planned"] for r in rows], color=BLUE, lw=1.5, label=rf"planned pulse $T_\infty^*$: {r1['planned'] * 100:.0f}% to {r50['planned'] * 100:.1f}%")
    c3.plot(k, [r["held"] for r in rows], color=BLUE, lw=1.3, ls=DASH, label=rf"cell held at $T_w$: {r1['held'] * 100:.0f}% to {r50['held'] * 100:.1f}%")
    c3.set_ylim(5e-4, 3)
    c3.set_ylabel(r"$\mathrm{Var}_{\mathrm{cool}}/\mathrm{Var}_{\mathrm{on}}$")
    c3.legend(loc="upper right", handlelength=1.8, borderaxespad=0.1, labelspacing=0.25, fontsize=6.4)
    for ax_, lab_ in ((c1, "(c)"), (c2, "(d)"), (c3, "(e)")):
        panel_label(ax_, lab_, dx=-0.22, dy=1.07)
    c2.text(0.5, 1.07, r"$N_{\mathrm{act}}=100$, $x_0=10$, $G_{\mathrm{th}}=5\times10^{-8}$ W/K", transform=c2.transAxes, fontsize=7, va="bottom", ha="center")
    save(fig, "fig2")


# ============================================================================================================ Figure 3
def fig3(D):
    fig = plt.figure(figsize=(W2, 6.1))
    top = fig.add_gridspec(1, 1, left=0.075, right=0.985, top=0.955, bottom=0.60)
    bot = fig.add_gridspec(1, 2, left=0.085, right=0.975, top=0.385, bottom=0.075, wspace=0.27)
    a = fig.add_subplot(top[0, 0])
    b, cc = fig.add_subplot(bot[0, 0]), fig.add_subplot(bot[0, 1])
    # (a) -------------------------------------------------------------------------------------------------
    d = D["fig3a"]
    T = np.array(d["T"])
    dx = max(abs(e["dtheta"]) for e in d["exact"])
    a.axvspan(600, d["T_clip"], color=SHADE, lw=0, zorder=0)
    a.plot(T, np.clip(d["formula"], 0, None), color=INK, lw=1.5, zorder=2)
    a.plot(T, d["theta_min"], color=MUTED, lw=1.3, ls=DASH, zorder=2)
    size = {1: 10.0, 100: 6.6, 1000: 3.8}
    for kind, mk in (("ceiling", "o"), ("floor", "s")):
        for N in (1, 100, 1000):
            pts = [s for s in d["steady"] if s["kind"] == kind and int(s["N"]) == N]
            if not pts:
                continue
            xs_, ys_ = [s["Tw"] for s in pts], [s["theta"] for s in pts]
            if N == 1:
                a.plot(xs_, ys_, mk, mfc="none", mec=NCOL[N], mew=1.5, ms=size[N], ls="", zorder=4)
            else:
                a.plot(xs_, ys_, mk, color=NCOL[N], mec="white", mew=0.5, ms=size[N], ls="", zorder=5 if N == 100 else 6)
    a.plot([e["Tpeak"] for e in d["exact"]], [e["theta"] for e in d["exact"]], "D", mfc="none", mec=INK, mew=1.0, ms=7.5, ls="", zorder=7)
    a.axvline(d["T_clip"], color=MUTED, lw=0.5)
    a.text(d["T_clip"] + 12, 0.04, f"clip binds below {d['T_clip']:.0f} K", fontsize=7, color=MUTED, ha="left", va="bottom")
    a.axvline(2500, color=MUTED, lw=0.6, ls=DOT)
    a.text(2492, 0.04, "2500 K", fontsize=7, color=MUTED, ha="right", va="bottom")
    a.set_xlim(600, 2600), a.set_ylim(0, 1)
    a.set_xlabel(r"write temperature $T_w$ (K); for the exact pulses, $T_{\mathrm{peak}}$"), a.set_ylabel(r"noise split $\theta$")
    a.grid(which="minor", visible=False)
    hs = [Line2D([], [], color=INK, lw=1.5, label=r"$\theta^*=(T_w-2T_0)/(T_w-T_0)$"),
          Line2D([], [], color=MUTED, lw=1.3, ls=DASH, label=r"clip $\theta_{\min}(T_w)$, from $\mu\leq\mu_{\max}$"),
          Line2D([], [], color=INK, marker="o", mec="white", ls="", ms=5, label=r"steady optimum, ceiling binds (28): sits at 1000, 1500, 2000 or 2500 K"),
          Line2D([], [], color=INK, marker="s", mec="white", ls="", ms=5, label=r"steady optimum, floor $3\tau_{\mathrm{th}}$ binds (8): on the formula to $10^{-5}$"),
          Line2D([], [], color=INK, marker="D", mfc="none", ls="", ms=6, label=rf"exact RC pulse with cool-down (10): within {dx:.3f} of it")]
    leg1 = a.legend(handles=hs, loc="upper left", handlelength=1.8, borderaxespad=0.2, labelspacing=0.3, bbox_to_anchor=(0.16, 0.50), fontsize=7)
    a.add_artist(leg1)
    hn = [Line2D([], [], color=NCOL[n], marker="o", ls="", ms=5, label=rf"$N_{{\mathrm{{act}}}}={n}$") for n in (1, 100, 1000)]
    a.legend(handles=hn, loc="upper left", handlelength=1.0, borderaxespad=0.2, labelspacing=0.3, bbox_to_anchor=(0.77, 0.60), fontsize=7,
             title="color = defects\n(marker size only\nfor visibility)", title_fontsize=6.6, alignment="left")
    panel_label(a, "(a)")
    # (b) -------------------------------------------------------------------------------------------------
    d = D["fig3b"]
    b.axhline(1.10, color=MUTED, lw=0.7, ls=DASH)
    for key in ("100", "1000"):
        s = d[key]
        col = NCOL[int(key)]
        b.plot(s["fine"], s["steady_curve"], color=col, lw=1.2, ls=DASH, zorder=3)
        ths = np.array(s["ths"])
        sel = ths <= 0.99
        b.plot(ths[sel], np.array(s["exact_curve"])[sel], color=col, lw=1.4, marker="o", ms=2.0, zorder=4)
        for edge in s["exact_band"]:
            b.plot([min(edge, 0.99)], [1.10], "|", color=col, ms=11, mew=1.8, zorder=6)
        for edge in s["steady_band"]:
            b.plot([min(edge, 0.99)], [1.10], "|", color=col, ms=6, mew=1.2, zorder=6)
    b.set_xlim(0.15, 0.99), b.set_ylim(0.98, 1.5)
    b.set_xlabel(r"noise split $\theta$"), b.set_ylabel(r"$E(\theta)/E_{\min}$")
    b.grid(which="minor", visible=False)
    hb = [Line2D([], [], color=NCOL[100], lw=1.4, label=r"$N_{\mathrm{act}}=100$, ceiling-binding"),
          Line2D([], [], color=NCOL[1000], lw=1.4, label=r"$N_{\mathrm{act}}=1000$, floor-binding"),
          Line2D([], [], color=MUTED, lw=1.4, ls="-", marker="o", ms=2.0, label="exact RC pulse + cool-down"),
          Line2D([], [], color=MUTED, lw=1.2, ls=DASH, label="steady heating")]
    b.legend(handles=hb, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, handlelength=1.8, borderaxespad=0.0, labelspacing=0.25, columnspacing=1.0, fontsize=6.6,
             title=r"$G_{\mathrm{th}}=5\times10^{-8}$ W/K, $T_{\mathrm{cap}}=2500$ K", title_fontsize=6.8, alignment="left")
    s100, s1000 = d["100"], d["1000"]
    b.text(0.985, 0.975, "10% band (ticks on the 1.10 line,\nlong = exact, short = steady)\n" +
           rf"$N_{{\mathrm{{act}}}}=100$: steady [{s100['steady_band'][0]:.3f}, {s100['steady_band'][1]:.3f}]" + "\n" + rf"exact [{s100['exact_band'][0]:.3f}, {s100['exact_band'][1]:.3f}]" + "\n" +
           rf"$N_{{\mathrm{{act}}}}=1000$: steady [{s1000['steady_band'][0]:.3f}, {s1000['steady_band'][1]:.3f}]" + "\n" + rf"exact [{s1000['exact_band'][0]:.3f}, {s1000['exact_band'][1]:.3f}]",
           transform=b.transAxes, fontsize=6.6, va="top", ha="right", color=INK)
    b.text(0.80, 1.108, "1.10", fontsize=6.8, color=MUTED, ha="left", va="bottom", transform=b.get_yaxis_transform())
    panel_label(b, "(b)", dx=-0.17, dy=1.22)
    # (c) -------------------------------------------------------------------------------------------------
    d = D["fig3c"]
    T = np.array(d["T"])
    cc.axvspan(650, d["usable"], color=LIGHTBLUE, lw=0, zorder=0)
    cc.axhline(4.0 / 3.0, color=INK, lw=0.8, ls=DASH)
    cc.text(2700, 4.0 / 3.0 + 0.2, r"$\beta=4/3$", fontsize=7, va="bottom", ha="left")
    for N in (1, 100, 1000):
        cc.plot(T, d["beta"][str(N)], color=NCOL[N], lw=1.5, zorder=3)
        cc.plot([d["roots"][str(N)]], [4.0 / 3.0], "o", color=NCOL[N], ms=4.8, mec="white", mew=0.6, zorder=5)
    cc.text(1575, 11.3, "usable zone, $T_w\\leq2500$ K", fontsize=7, color=INK, ha="center", va="top")
    cc.set_xlim(650, 5000), cc.set_ylim(0, 11.5)
    cc.set_xlabel(r"write temperature $T_w$ (K)"), cc.set_ylabel(r"$\beta=-(T_w-T_0)\,\mathrm{d}\ln\tau_{req}/\mathrm{d}T_w$")
    cc.grid(which="minor", visible=False)
    hc = [Line2D([], [], color=NCOL[n], lw=1.5, marker="o", ms=4.5, mec="white", label=rf"$N_{{\mathrm{{act}}}}={n}$: {d['roots'][str(n)]:.0f} K") for n in (1, 100, 1000)]
    cc.legend(handles=hc, loc="upper right", handlelength=2.0, borderaxespad=0.2, labelspacing=0.3, fontsize=7, title=r"$\beta=4/3$ crossing", title_fontsize=7, alignment="left",
              bbox_to_anchor=(1.0, 0.86))
    panel_label(cc, "(c)", dx=-0.17, dy=1.06)
    cc.text(0.11, 1.03, r"along $\theta^*(T_w)$, $x_0=10$", transform=cc.transAxes, fontsize=7, va="bottom", ha="left")
    save(fig, "fig3")


# ============================================================================================================ Figure 4
def fig4(D):
    d = D["fig4"]
    s1, s2, s3, s4 = d["sec1"], d["sec2"], d["sec3"], d["sec4"]
    fig = plt.figure(figsize=(W2, 5.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.75, 1.05], left=0.085, right=0.985, top=0.945, bottom=0.085, hspace=0.46, wspace=0.40)
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    b1, b2 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    c1, c2 = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])
    # (a) -------------------------------------------------------------------------------------------------
    marks = {"F = 1.000 (x -> infinity)": ("o", BLUE, dict(ms=8.5, mfc="none", mew=1.3, mec=BLUE), r"$F=1.000$"),
             "F = 1.105 (x = 3)": ("s", VERM, dict(ms=5.6, mec="white", mew=0.3), r"$F=1.105$"),
             "F = 4.082 (x = 0.5)": ("^", GREEN, dict(ms=3.6, mec="white", mew=0.3), r"$F=4.082$")}
    e2 = np.linspace(0, 0.0425, 50)
    a1.plot(e2, s1["cK1"] * e2, color=INK, lw=1.0, zorder=2)
    a1.plot(e2, s2["cK2"] * e2, color=INK, lw=1.0, ls=DASH, zorder=2)
    handles = []
    for lab, (mk, col, kw, nm) in marks.items():
        t = np.array(s1["table"][lab])
        for ax, scale in ((a1, t[:, 0]), (a2, np.ones(len(t)))):
            ax.errorbar(t[:, 0], t[:, 1] * scale, yerr=t[:, 2] * scale, fmt=mk, color=col, lw=0.9, capsize=1.6, zorder=4, **kw)
        handles.append(Line2D([], [], marker=mk, color=col, ls="", label=nm, **kw))
    t2 = np.array(s2["table"])
    for ax, scale in ((a1, t2[:, 0]), (a2, np.ones(len(t2)))):
        ax.errorbar(t2[:, 0], t2[:, 1] * scale, yerr=t2[:, 2] * scale, fmt="D", color=INK, ms=4.6, mec="white", mew=0.3, lw=0.9, capsize=1.6, zorder=4)
    handles.append(Line2D([], [], marker="D", color=INK, ls="", ms=4.6, label=r"$F=1.105$, lr 0.01"))
    a1.set_xlim(0, 0.0425), a1.set_ylim(0, 1.1)
    a1.set_ylabel(r"weight variance $\sigma_w^2$ (write noise only)")
    a1.set_xlabel(r"write-noise level $\varepsilon^2$")
    a1.text(0.0335, 0.93, rf"lr 0.01: $cK_{{\mathrm{{eff}}}}={s2['cK2']:.2f}$ (dashed)", fontsize=6.6, ha="right", va="center")
    a1.text(0.0425, 0.17, rf"lr 0.02: $cK_{{\mathrm{{eff}}}}={s1['cK1']:.2f}$ (solid)", fontsize=6.6, ha="right", va="center")
    a1.text(0.0425, 0.075, "points: mean of 2000 runs\nbars: ±1 s.e.", fontsize=6.0, ha="right", va="center", color=MUTED)
    a2.axhline(s1["cK1"], color=INK, lw=0.6, ls=DOT)
    a2.axhline(s2["cK2"], color=INK, lw=0.6, ls=DOT)
    a2.text(0.0295, s1["cK1"] + 0.5, f"{s1['cK1']:.2f}", fontsize=6.6, ha="center", va="bottom")
    a2.text(0.0295, s2["cK2"] + 0.5, f"{s2['cK2']:.2f}", fontsize=6.6, ha="center", va="bottom")
    a2.set_xlim(0, 0.0425), a2.set_ylim(10, 28)
    a2.set_xlabel(r"write-noise level $\varepsilon^2$"), a2.set_ylabel(r"$\sigma_w^2/\varepsilon^2$")
    a2.set_yticks([12, 16, 20, 24, 28])
    a2.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.50), ncol=2, handlelength=1.0, columnspacing=1.0, labelspacing=0.3, fontsize=6.6,
              borderaxespad=0.0, title="lr 0.02 unless stated", title_fontsize=6.4)
    panel_label(a1, "(a)", dy=1.03)
    panel_label(a2, "(d)", dy=1.05)
    # (b) -------------------------------------------------------------------------------------------------
    r3 = np.array(s3["rows"])
    lim = np.array([0.0035, 0.056])
    b1.set_xscale("log"), b1.set_yscale("log")
    b1.plot(lim, lim, color=INK, lw=1.0, label=r"identity, $\Delta\sigma^2=\eta^2$")
    b1.errorbar(r3[:, 0], r3[:, 1], yerr=r3[:, 2], fmt="o", color=BLUE, ms=4.6, mec="white", mew=0.4, lw=0.9, capsize=1.6, zorder=4, label="Monte Carlo")
    for eta2_, m_, se_ in r3:
        b1.text(eta2_ * 1.1, m_ * 0.86, f"{m_ / eta2_:.3f}", fontsize=6.4, color=MUTED, va="top", ha="left")
    b1.set_xlim(*lim), b1.set_ylim(*lim)
    b1.set_xlabel(r"retention variance $\eta^2$"), b1.set_ylabel(r"$\sigma_{\mathrm{tot}}^2-\sigma_w^2$")
    b1.set_xticks([0.005, 0.01, 0.02, 0.04]), b1.set_xticklabels(["0.005", "0.01", "0.02", "0.04"])
    b1.set_yticks([0.005, 0.01, 0.02, 0.04]), b1.set_yticklabels(["0.005", "0.01", "0.02", "0.04"])
    plain_log(b1)
    b1.legend(loc="upper left", handlelength=1.6, borderaxespad=0.1, labelspacing=0.25, fontsize=6.6)
    b1.text(0.98, 0.04, r"labels: measured / $\eta^2$", transform=b1.transAxes, fontsize=6.4, ha="right", color=MUTED)
    rows = s4["rows"]
    th = np.array([r["th"] for r in rows])
    sig2 = s4["sig2"]
    dev = max(abs(r["sig_tot"] / sig2 - 1) for r in rows)
    b2.bar(th, th * sig2, width=0.15, color="#9ec5e0", edgecolor="white", lw=0.6, label=r"write, $\theta\sigma^2$ (design)", zorder=2)
    b2.bar(th, (1 - th) * sig2, width=0.15, bottom=th * sig2, color="#f0b98a", edgecolor="white", lw=0.6, label=r"retention, $(1-\theta)\sigma^2$ (design)", zorder=2)
    b2.errorbar(th, [r["sig_tot"] for r in rows], yerr=[r["sig_tot_se"] for r in rows], fmt="o", color=INK, ms=3.8, mec="white", mew=0.4, lw=0.9, capsize=1.8, zorder=5,
                label=rf"measured $\sigma_{{\mathrm{{tot}}}}^2$ (within {dev * 100:.1f}% of {sig2})")
    b2.axhline(sig2, color=INK, lw=0.6, ls=DOT)
    b2.set_xlim(0.0, 1.0), b2.set_ylim(0, 0.0335)
    b2.set_xlabel(r"noise split $\theta$"), b2.set_ylabel(r"weight variance $\sigma_{\mathrm{tot}}^2$")
    b2.set_xticks(th)
    b2.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1, labelspacing=0.25, fontsize=6.2, bbox_to_anchor=(0.0, 1.0))
    panel_label(b1, "(b)", dy=1.03)
    panel_label(b2, "(e)", dy=1.05)
    # (c) -------------------------------------------------------------------------------------------------
    sym = np.array([r["sym"] for r in rows])
    sse = np.array([r["sym_se"] for r in rows])
    c1.fill_between(th, [r["lo"] for r in rows], [r["hi"] for r in rows], color=LIGHTBLUE, lw=0, zorder=0)
    c1.plot(th, [r["hi"] for r in rows], color=BLUE, lw=1.1, ls=(0, (1, 1.6)), zorder=2)
    c1.plot(th, [r["lo"] for r in rows], color=BLUE, lw=1.2, ls=DASH, zorder=2)
    c1.plot(th, [r["iso"] for r in rows], color=VERM, lw=1.2, ls=DASH, zorder=2)
    c1.plot(th, [r["pr"] for r in rows], color=INK, lw=1.0, zorder=3)
    c1.errorbar(th, sym, yerr=sse, fmt="o", color=INK, ms=4.4, mec="white", mew=0.4, lw=0.9, capsize=1.8, zorder=5)
    c1.set_xlim(0.0, 1.0), c1.set_ylim(0.12, 0.26)
    c1.set_xlabel(r"noise split $\theta$")
    c1.set_ylabel(r"symmetrized excess risk (units of $\delta w_{\mathrm{typ}}^2$)")
    hc = [Line2D([], [], color=BLUE, lw=1.1, ls=(0, (1, 1.6)), label=r"upper: $(\lambda_1-\lambda_d)\sum_{j\geq2}e_j^2$"),
          Line2D([], [], color=INK, lw=1.0, marker="o", ms=4, label="Monte Carlo (points),\nfirst-order expansion (line)"),
          Line2D([], [], color=BLUE, lw=1.2, ls=DASH, label=r"perpendicular: $(\lambda_1-\lambda_2)\sum_{j\geq2}e_j^2$"),
          Line2D([], [], color=VERM, lw=1.2, ls=DASH, label=r"isotropic: $(\lambda_1-\lambda_2)(d-1)\sigma_{\mathrm{tot}}^2$")]
    c1.legend(handles=hc, loc="center", bbox_to_anchor=(0.5, 0.50), handlelength=1.8, labelspacing=0.35, fontsize=6.0, borderaxespad=0.0)
    panel_label(c1, "(c)", dy=1.03)
    panel_label(c2, "(f)", dy=1.05)
    shares = np.array([r["share"] for r in rows])
    tt = np.linspace(0, 1, 50)
    c2.plot(tt, tt * s4["s_write"] + (1 - tt) * (s4["D"] - 1) / s4["D"], color=INK, lw=1.0, label=rf"mixture law ${s4['s_write']:.3f}\,\theta+0.875\,(1-\theta)$")
    c2.plot(th, shares, "o", color=INK, ms=4.2, mec="white", mew=0.4, zorder=4, label="measured")
    c2.set_xlim(0, 1), c2.set_ylim(0.86, 0.96)
    c2.set_xlabel(r"noise split $\theta$"), c2.set_ylabel("perpendicular share")
    c2.set_yticks([0.88, 0.90, 0.92, 0.94])
    c2.legend(loc="lower right", handlelength=1.5, borderaxespad=0.1, labelspacing=0.25, fontsize=6.4)
    save(fig, "fig4")


def main():
    D = fig_data.get()
    fig1(D), fig2(D), fig3(D), fig4(D)


if __name__ == "__main__":
    main()
    sys.exit(0)
