#!/usr/bin/env python3
"""Data stage for Figures 1 to 4 of the energy-retention-precision manuscript.

Every number that make_figures.py plots is produced here, either
  * by the functions of check_framework.py, parsed out of that file with `ast` and executed without running its
    print statements, loops and tests (so the plotted curves are the audited functions, not copies), or
  * by mc_data.json, which mc_prop2.py writes (fixed seeds).
After computing, each series is asserted against the value that the check scripts print and the text quotes.
A failed assertion stops the script before any figure is drawn.

Run:  python fig_data.py     (about 3 to 5 minutes; writes fig_data.json and figures_data_log.txt)
make_figures.py calls build() itself when fig_data.json is missing or older than its inputs.
"""
import ast
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FW_PATH = os.path.join(HERE, "check_framework.py")
MC_PATH = os.path.join(HERE, "mc_data.json")
OUT_PATH = os.path.join(HERE, "fig_data.json")

FW_FUNCS = {"h", "coth_half", "R_of", "min_Tw", "bill", "best_bill", "theta_opt", "bill_cont", "tau_req_fn",
            "band_cont", "T_of_s", "cool_var", "steady_hold_tail", "hop_integrals", "T_inf_for_mu", "steady_T",
            "exact_square_pulse", "exact_E_of_theta", "opt_exact_cool", "exact_band_cool"}
FW_CONSTS = {"kBT_eV", "T0", "ALPHA", "EV", "TAU_RET", "MU_MAX", "C_TH", "G_TH", "TAU_TH", "N_SITES",
             "_GL_X", "_GL_W", "_CX", "_CW", "_COOL_PANELS"}


def load_framework(path=FW_PATH):
    """Execute only the imports, the constants in FW_CONSTS and the functions in FW_FUNCS of check_framework.py."""
    src = open(path).read()
    tree = ast.parse(src)
    keep = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            keep.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name in FW_FUNCS:
            keep.append(n)
        elif isinstance(n, ast.Assign):
            names = set()
            for t in n.targets:
                names |= {t.id} if isinstance(t, ast.Name) else {e.id for e in t.elts if isinstance(e, ast.Name)}
            if names and names <= FW_CONSTS:
                keep.append(n)
    ns = {"__name__": "check_framework_extract"}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    missing = (FW_FUNCS | FW_CONSTS) - set(ns)
    assert not missing, f"not extracted: {missing}"
    # The cool-down energy of section T5 lives in a function nested inside exact_band_cool. Pull that nested
    # function out unchanged (N, G, Tc become the arguments of a factory) so the curve and the logged band use one code path.
    outer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "exact_band_cool")
    inner = next(n for n in outer.body if isinstance(n, ast.FunctionDef) and n.name == "E_of")
    factory = ast.parse("def make_E_cool(N, G, Tc):\n    pass").body[0]
    factory.body = [inner, ast.Return(value=ast.Name(id="E_of", ctx=ast.Load()))]
    ast.fix_missing_locations(factory)
    exec(compile(ast.Module(body=[factory], type_ignores=[]), path, "exec"), ns)
    return ns


def sha(*paths):
    m = hashlib.sha256()
    for p in paths:
        m.update(open(p, "rb").read())
    return m.hexdigest()


LOG = []


def say(msg=""):
    print(msg)
    LOG.append(msg)


def close(name, got, want, tol):
    ok = abs(got - want) <= tol
    say(f"   [{'PASS' if ok else 'FAIL'}] {name}: {got:.6g} (logged {want:.6g}, tolerance {tol:g})")
    assert ok, name


def build():
    t_start = time.time()
    fw = load_framework()
    h, coth_half, R_of, min_Tw = fw["h"], fw["coth_half"], fw["R_of"], fw["min_Tw"]
    T0, C_TH, G_TH, kBT_eV, EV = fw["T0"], fw["C_TH"], fw["G_TH"], fw["kBT_eV"], fw["EV"]
    MU_MAX, ALPHA = fw["MU_MAX"], fw["ALPHA"]
    from scipy.optimize import brentq, minimize_scalar
    D = {"consts": dict(T0=T0, C_TH=C_TH, G_TH=G_TH, kBT_eV=kBT_eV, MU_MAX=MU_MAX, ALPHA=ALPHA,
                        tau_th=C_TH / G_TH, tau_ret=fw["TAU_RET"])}
    eta, eps = 0.5, 0.1
    MVCM_PER_X = kBT_eV / (2 * 0.3) * 10.0          # field per unit x for q = 2e, d = 0.3 nm, in MV/cm (Sec. III)
    D["consts"]["MVCM_PER_X"] = MVCM_PER_X

    # ------------------------------------------------------------------------------------------------ Figure 1
    say("FIGURE 1")
    R10 = R_of(10e-9, eta)
    R1 = R_of(1e-9, eta)
    xs = np.geomspace(0.1, 100.0, 600)
    f1 = R10 * xs / h(xs)
    f2 = xs * coth_half(xs) / eps ** 2
    x_star = brentq(lambda x: np.exp(ALPHA * x) + np.exp((ALPHA - 1) * x) - R10 * eps ** 2, 1e-9, 400.0)
    E_star = x_star * coth_half(x_star) / eps ** 2
    caps = [2.32, 10.0, 20.0]
    Rh = [R10 / float(h(c)) for c in caps]
    f1_caps = [c * r for c, r in zip(caps, Rh)]
    x_need10 = brentq(lambda x: np.log(h(x)) - np.log(R10 / MU_MAX), 1e-3, 300.0)
    x_need1 = brentq(lambda x: np.log(h(x)) - np.log(R1 / MU_MAX), 1e-3, 300.0)
    close("R (10 ns, 10 yr, eta 0.5) / 1e17", R10 / 1e17, 2.52, 0.005)
    close("crossing x*", x_star, 70.9, 0.05)
    close("E at crossing (k_B T0)", E_star, 7.093e3, 1.0)
    close("E at crossing (aJ)", E_star * kBT_eV * EV * 1e18, 29.4, 0.05)
    close("x_need for mu_max = 1e3 (10 ns)", x_need10, 66.3, 0.05)
    close("field at x_need (MV/cm)", x_need10 * MVCM_PER_X, 28.6, 0.05)
    for c, r, want in zip(caps, Rh, (8.78e16, 1.70e15, 1.15e13)):
        close(f"R/h at x_max = {c}", r / want, 1.0, 0.005)
    for c, want in zip(caps, (1.0, 4.3, 8.6)):
        close(f"field at x = {c} (MV/cm)", c * MVCM_PER_X, want, 0.05)
    xm = np.linspace(1.0, 80.0, 800)
    lP = coth_half(xm) / eps ** 2
    bnd10 = np.maximum(lP, R10 / h(xm))
    bnd1 = np.maximum(lP, R1 / h(xm))
    gap = {c: float(np.log10(max(coth_half(c) / eps ** 2, R10 / float(h(c))) / MU_MAX)) for c in (2.32, 10.0, 20.0)}
    say(f"   orders of magnitude between the boundary and mu_max = 1e3 (10 ns): {gap}")
    assert 10.0 < gap[20.0] < 10.2 and 13.8 < gap[2.32] < 14.0
    D["fig1"] = dict(x=xs.tolist(), f1=f1.tolist(), f2=f2.tolist(), x_star=x_star, E_star=E_star,
                     E_star_aJ=E_star * kBT_eV * EV * 1e18, caps=caps, f1_caps=f1_caps, Rh=Rh, R10=R10, R1=R1,
                     two_over_eps2=2.0 / eps ** 2, xm=xm.tolist(), bnd10=bnd10.tolist(), bnd1=bnd1.tolist(),
                     x_need10=x_need10, x_need1=x_need1, gap=gap)

    # ------------------------------------------------------------------------------------------------ Figure 2
    say("\nFIGURE 2")
    # (a) T_w against tau_w
    tau_ws = np.geomspace(1e-11, 1e-7, 49)
    tw_curves = {}
    for N in (100.0, 1000.0):
        for x0 in (2.32, 10.0, 20.0):
            vals = []
            for tw in tau_ws:
                out = min_Tw(x0, 1e-13, float(tw), eta, eps, N_act=N)
                vals.append(np.nan if out is None else out[0])
            tw_curves[f"{int(N)}_{x0}"] = vals
    logged_Tw = {(100, 10e-9, 2.32): 1409, (100, 10e-9, 10.0): 1107, (100, 10e-9, 20.0): 964,
                 (100, 1e-9, 2.32): 2051, (100, 1e-9, 10.0): 1408, (100, 1e-9, 20.0): 1207,
                 (1000, 10e-9, 2.32): 1163, (1000, 10e-9, 10.0): 968, (1000, 10e-9, 20.0): 854,
                 (1000, 1e-9, 2.32): 1498, (1000, 1e-9, 10.0): 1170, (1000, 1e-9, 20.0): 1025}
    for (N, tw, x0), want in logged_Tw.items():
        got = min_Tw(x0, 1e-13, tw, eta, eps, N_act=float(N))[0]
        close(f"T_w at N_act={N}, tau_w={tw:.0e}, x0={x0}", got, want, 0.51)
    D["fig2a"] = dict(tau_w=tau_ws.tolist(), curves=tw_curves, three_tau_th=3 * C_TH / G_TH)
    close("3 tau_th (ps)", 3 * C_TH / G_TH * 1e12, 61.2, 0.1)

    # (b) E_th and P over G_th
    Gs = np.geomspace(1e-8, 2e-7, 40)
    sweep = {}
    for N in (100.0, 1000.0):
        for tw in (10e-9, 1e-9):
            Tw = min_Tw(10.0, 1e-13, tw, eta, eps, N_act=N)[0]
            dT = Tw - T0
            Eg = [(C_TH + g * tw) * dT * 1e15 for g in Gs]
            Pg = [g * dT * 1e6 for g in Gs]
            key = f"{int(N)}_{int(round(tw * 1e9))}ns"
            anchors = {}
            for g in (1e-8, 5e-8, 9e-8, 2e-7):
                anchors[f"{g:.0e}"] = [(C_TH + g * tw) * dT * 1e15, g * dT * 1e6]
            sweep[key] = dict(Tw=Tw, E=Eg, P=Pg, anchors=anchors, k_at_1e8=tw / (C_TH / 1e-8))
    logged_EP = {"100_10ns": {"1e-08": (81.5, 8.1), "5e-08": (404.3, 40.4), "9e-08": (727.1, 72.6), "2e-07": (1614.8, 161.4)},
                 "100_1ns": {"1e-08": (12.2, 11.1)}, "1000_1ns": {"1e-08": (9.6, 8.7)}}
    for key, d in logged_EP.items():
        for gk, (E_, P_) in d.items():
            close(f"E_th {key} G={gk} (fJ)", sweep[key]["anchors"][gk][0], E_, 0.051)
            close(f"P {key} G={gk} (uW)", sweep[key]["anchors"][gk][1], P_, 0.051)
    close("k = tau_w / tau_th at G = 1e-8, 1 ns", sweep["100_1ns"]["k_at_1e8"], 9.8, 0.05)
    # the two k = 9.8 cells (section T7): cool-down variance fraction with the cell held at its own T_w
    flag = {}
    for N, want in ((100.0, 0.0076), (1000.0, 0.0054)):
        Tw_, Ea_, mu_, xw_ = min_Tw(10.0, 1e-13, 1e-9, eta, eps, N_act=N)
        Rlog = np.log(2 * fw["TAU_RET"] / (eta ** 2 * mu_ ** 2 * 1e-13 / N))
        k_ = 1e-9 / (C_TH / 1e-8)
        v = fw["steady_hold_tail"](Tw_, k_, Rlog, 10.0)
        flag[int(N)] = v
        close(f"Var_cool/Var_on of the k = 9.8 cell, N_act = {int(N)}", v, want, 5e-5)
    D["fig2b"] = dict(G=Gs.tolist(), sweep=sweep, flag=flag,
                      G_anchor=9e-8, P_ref_uW=100.0, dT_ref=1100.0, G_implied=100e-6 / 1100.0)
    close("G_th implied by 1100 K at 100 uW (1e-8 W/K)", 100e-6 / 1100.0 / 1e-8, 9.09, 0.005)

    # (c) k = tau_w / tau_th at N_act = 100
    ks = np.unique(np.concatenate([np.geomspace(1.0, 50.0, 29), [1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0]]))
    rows = []
    N = 100.0
    ratio_tau = C_TH / G_TH / (1e-13 / N)
    for k in ks:
        tau_w_ = k * C_TH / G_TH
        Tw_, Ea_, mu_, xw_ = min_Tw(10.0, 1e-13, tau_w_, eta, eps, N_act=N)
        Rlog = Ea_ / kBT_eV
        Tinf = fw["T_inf_for_mu"](mu_, k, Rlog, 10.0, ratio_tau)
        a2, b2 = fw["hop_integrals"](Tinf, k, Rlog, 10.0)
        _, b2c = fw["hop_integrals"](Tinf, k, Rlog, 10.0, cool=True)
        frac_planned = (b2c - b2) / b2
        frac_hold = fw["steady_hold_tail"](Tw_, k, Rlog, 10.0)
        Tpk = T0 + (Tinf - T0) * (1.0 - np.exp(-k))
        a_, _b = fw["hop_integrals"](Tw_, k, Rlog, 10.0)
        exact = ratio_tau * a_ / mu_
        Lam = Rlog * T0 / Tw_
        lag_b = np.log(Lam * (1 - T0 / Tw_)) + np.euler_gamma
        rows.append(dict(k=float(k), Tw=Tw_, mu_tr=float(exact), overshoot=float((Tpk - T0) / (Tw_ - T0)),
                         bare=float((k - lag_b) / k), planned=float(frac_planned), held=float(frac_hold)))
    logged_c = {1.0: (0.036, 1.487, -1.000, 0.827, 0.183), 2.0: (0.171, 1.311, -0.093, 0.269, 0.074),
                3.0: (0.324, 1.220, 0.244, 0.128, 0.044), 5.0: (0.541, 1.125, 0.528, 0.048, 0.024),
                10.0: (0.757, 1.052, 0.754, 0.014, 0.010), 20.0: (0.875, 1.022, 0.873, 0.005, 0.004),
                50.0: (0.948, 1.008, 0.947, 0.002, 0.001)}
    for r in rows:
        if r["k"] in logged_c:
            want = logged_c[r["k"]]
            got = (r["mu_tr"], r["overshoot"], r["bare"], r["planned"], r["held"])
            for nm, g_, w_ in zip(("mu_tr/mu", "overshoot", "bare (k-lag)/k", "Var_cool/Var_on planned", "steady-held"), got, want):
                close(f"k = {r['k']:g}: {nm}", g_, w_, 6e-4)
    D["fig2c"] = dict(rows=rows)

    # ------------------------------------------------------------------------------------------------ Figure 3
    say("\nFIGURE 3")
    bill_cont, tau_req_fn = fw["bill_cont"], fw["tau_req_fn"]
    sig2, cK, x0 = 0.04, 4.0, 10.0
    theta_min = lambda T: coth_half(x0 * T0 / T) * cK / (sig2 * MU_MAX)
    close("theta_min(2 T0)", float(theta_min(2 * T0)), 0.1014, 5e-5)
    form = lambda T: (T - 2 * T0) / (T - T0)
    T_clip = brentq(lambda T: form(T) - theta_min(T), 601.0, 700.0, xtol=1e-9)
    say(f"   the clip theta_min(T_w) meets (T_w - 2 T0)/(T_w - T0) at T_w = {T_clip:.1f} K (theta = {float(form(T_clip)):.4f})")
    assert 630.0 < T_clip < 640.0
    Tg = np.linspace(600.0, 2600.0, 401)
    # (a) 36 steady optima, classified as in section N of check_framework.py
    steady = []
    counts = {"ceiling": 0, "floor": 0, "interior": 0, "infeasible": 0}
    for N in (1.0, 100.0, 1000.0):
        for G in (1e-8, 5e-8, 2e-7):
            for Tc in (1000.0, 1500.0, 2000.0, 2500.0):
                f = lambda th: bill_cont(th, Tc, tau0_eff=1e-13 / N, G=G)[0]
                res = minimize_scalar(f, bounds=(0.05, 0.99), method="bounded", options={"xatol": 1e-8})
                b, T_opt = bill_cont(res.x, Tc, tau0_eff=1e-13 / N, G=G)
                if b >= 1e29:
                    counts["infeasible"] += 1
                    continue
                ratio_ = tau_req_fn(res.x, T_opt, N) / (3.0 * C_TH / G)
                kind = "ceiling" if T_opt >= Tc - 1e-3 else ("floor" if abs(ratio_ - 1.0) < 1e-3 else "interior")
                counts[kind] += 1
                steady.append(dict(N=N, G=G, Tc=Tc, theta=float(res.x), Tw=float(T_opt), kind=kind, bill_fJ=float(b * 1e15),
                                   dtheta=float(res.x - form(T_opt))))
    say(f"   steady optima: {counts}")
    assert counts == {"ceiling": 28, "floor": 8, "interior": 0, "infeasible": 0}, counts
    dth_ceiling = max(abs(s["dtheta"]) for s in steady if s["kind"] == "ceiling")
    dth_floor = max(abs(s["dtheta"]) for s in steady if s["kind"] == "floor")
    say(f"   |theta* - formula at the optimal T_w|: ceiling-binding up to {dth_ceiling:.4f}, floor-binding up to {dth_floor:.4f}")
    close("floor-binding |theta* - formula| (section J3 logs 8.7e-06 with continuous T_w)", dth_floor, 8.7e-6, 1e-6)
    assert dth_ceiling < 5e-5
    # exact RC + cool-down optima (section T4)
    T4 = [((100.0, 5e-8, 2000.0), (0.820, 1996.4, 20.263)), ((100.0, 5e-8, 2500.0), (0.855, 2499.8, 11.741)),
          ((100.0, 1e-8, 2000.0), (0.810, 1994.5, 7.066)), ((100.0, 1e-8, 2500.0), (0.845, 2487.7, 5.263)),
          ((1000.0, 5e-8, 2000.0), (0.810, 1999.2, 5.960)), ((1000.0, 5e-8, 2500.0), (0.845, 2486.2, 4.563)),
          ((1000.0, 1e-8, 2000.0), (0.800, 1995.6, 3.157)), ((1000.0, 1e-8, 2500.0), (0.830, 2297.4, 2.995)),
          ((1000.0, 2e-7, 2000.0), (0.820, 1995.9, 13.339)), ((1000.0, 2e-7, 2500.0), (0.850, 2493.6, 8.283))]
    exact = []
    for (N, G, Tc), (th_w, Tp_w, E_w) in T4:
        b = fw["opt_exact_cool"](N, G, Tc)
        E_, th_, k_, Ti_, Tpk_, mu_ = b
        close(f"exact+cool optimum (N={N:.0f}, G={G:.0e}, cap {Tc:.0f}) theta", th_, th_w, 5e-4)
        close(f"   T_peak", Tpk_, Tp_w, 0.051)
        close(f"   E (fJ)", E_ * 1e15, E_w, 5e-4)
        exact.append(dict(N=N, G=G, Tc=Tc, theta=float(th_), Tpeak=float(Tpk_), k=float(k_), E_fJ=float(E_ * 1e15),
                          dtheta=float(th_ - form(Tpk_))))
    dth_ex = max(abs(e["dtheta"]) for e in exact)
    say(f"   |theta_exact - formula at T_peak| up to {dth_ex:.3f}")
    close("largest exact-versus-formula theta difference", dth_ex, 0.023, 6e-4)
    D["fig3a"] = dict(T=Tg.tolist(), formula=form(Tg).tolist(), theta_min=theta_min(Tg).tolist(), T_clip=T_clip,
                      steady=steady, exact=exact, counts=counts)

    # (b) E(theta) / E_min, ceiling-binding (N = 100) against floor-binding (N = 1000), G = 5e-8, T_cap = 2500 K
    ths = np.array(list(np.arange(0.15, 0.9501, 0.025)) + [0.96, 0.97, 0.98, 0.99, 0.995])
    fine = np.linspace(0.15, 0.99, 85)
    cases = {}
    logged_band = {(100.0, 5e-8, 2500.0): dict(steady=(0.6248, 0.9780), cool=(0.586, 0.981), kind="ceiling"),
                   (1000.0, 5e-8, 2500.0): dict(steady=(0.2705, 0.9975), cool=(0.465, 0.991), kind="floor")}
    for (N, G, Tc), want in logged_band.items():
        th_s, b_s, lo_s, hi_s = fw["band_cont"](Tc, N, G)
        close(f"steady band low edge (N={N:.0f}, G={G:.0e}, cap {Tc:.0f})", lo_s, want["steady"][0], 5e-4)
        close(f"steady band high edge", hi_s, want["steady"][1], 5e-4)
        steady_curve = [bill_cont(t, Tc, tau0_eff=1e-13 / N, G=G)[0] / b_s for t in fine]
        E_of = fw["make_E_cool"](N, G, Tc)
        Es = np.array([E_of(t) for t in ths])
        th0, lo_c, hi_c = fw["exact_band_cool"](N, G, Tc)
        close(f"exact+cool-down band low edge", lo_c, want["cool"][0], 5e-4)
        close(f"exact+cool-down band high edge", hi_c, want["cool"][1], 5e-4)
        i0 = int(np.argmin(Es))
        assert abs(ths[i0] - th0) < 1e-12
        cases[f"{int(N)}"] = dict(N=N, G=G, Tc=Tc, kind=want["kind"], theta_steady=float(th_s), steady_band=[lo_s, hi_s],
                                  fine=fine.tolist(), steady_curve=steady_curve, ths=ths.tolist(),
                                  exact_curve=(Es / Es[i0]).tolist(), theta_exact=float(th0), exact_band=[lo_c, hi_c],
                                  E_min_exact_fJ=float(Es[i0] * 1e15))
        say(f"   N={N:.0f}: steady theta* {th_s:.3f}, steady band [{lo_s:.3f}, {hi_s:.3f}]; exact+cool theta {th0:.3f}, band [{lo_c:.3f}, {hi_c:.3f}]")
    D["fig3b"] = cases

    # (c) beta along theta*(T_w)
    def beta(T, N):
        m = lambda TT: tau_req_fn(form(TT), TT, N)
        return -(np.log(m(T + 1.0)) - np.log(m(T - 1.0))) / 2.0 * (T - T0)
    Tb = np.linspace(650.0, 5000.0, 436)
    bet = {}
    roots = {}
    for N in (1.0, 100.0, 1000.0):
        bet[f"{int(N)}"] = [float(beta(T, N)) for T in Tb]
        roots[f"{int(N)}"] = brentq(lambda T: beta(T, N) - 4.0 / 3.0, 2500.0, 6000.0)
    for N, want in ((1.0, 4088), (100.0, 4497), (1000.0, 4702)):
        close(f"beta = 4/3 crossing, N_act = {N:.0f} (K)", roots[f"{int(N)}"], want, 0.5)
    logged_beta = {1.0: (8.78, 8.77, 7.94, 7.02, 5.80, 4.27, 3.20, 2.43, 1.40),
                   100.0: (9.92, 9.85, 8.91, 7.88, 6.54, 4.86, 3.69, 2.84, 1.72),
                   1000.0: (10.49, 10.39, 9.39, 8.32, 6.91, 5.15, 3.93, 3.05, 1.88)}
    for N, vals in logged_beta.items():
        for T, want in zip((650, 800, 1000, 1200, 1500, 2000, 2500, 3000, 4000), vals):
            close(f"beta(N={N:.0f}, T={T})", float(beta(float(T), N)), want, 0.0051)
    D["fig3c"] = dict(T=Tb.tolist(), beta=bet, roots=roots, usable=2500.0)

    # ------------------------------------------------------------------------------------------------ Figure 4
    say("\nFIGURE 4")
    mc = json.load(open(MC_PATH))
    s1, s2, s3, s4 = mc["sec1"], mc["sec2"], mc["sec3"], mc["sec4"]
    close("c K_eff, lr 0.02 (F = 1.105, weighted mean)", s1["cK1"], 13.41, 0.005)
    close("c K_eff, lr 0.01 (weighted mean)", s2["cK2"], 24.85, 0.005)
    lab0 = list(s1["table"])
    for lab, want in zip(lab0, ((13.51, 13.39, 13.40, 13.47, 13.55), (13.42, 13.52, 13.37, 13.26, 13.48), (13.38, 13.39, 13.43, 13.40, 13.46))):
        for (e2, m, se), w in zip(s1["table"][lab], want):
            close(f"sigma_w^2/eps^2, {lab}, eps^2 = {e2}", m, w, 0.0051)
    for (e2, m, se), w in zip(s2["table"], (24.82, 24.90, 24.84)):
        close(f"lr 0.01, eps^2 = {e2}", m, w, 0.0051)
    for (eta2, m, se), w in zip(s3["rows"], (0.00483, 0.01018, 0.01961, 0.03945)):
        close(f"retention increment at eta^2 = {eta2}", m, w, 5.1e-6)
    thetas = []
    for r, (st, ss, sy, pr, lo_, hi_, sh) in zip(s4["rows"], ((0.01993, 0.00022, 0.1591, 0.1587, 0.1409, 0.2254, 0.8835),
                                                          (0.02007, 0.00023, 0.1610, 0.1610, 0.1438, 0.2301, 0.8955),
                                                          (0.01985, 0.00024, 0.1618, 0.1620, 0.1457, 0.2331, 0.9176),
                                                          (0.02018, 0.00027, 0.1658, 0.1658, 0.1505, 0.2408, 0.9322),
                                                          (0.01998, 0.00029, 0.1662, 0.1664, 0.1513, 0.2421, 0.9464))):
        th = r["th"]
        close(f"theta = {th}: sigma_tot^2", r["sig_tot"], st, 5.1e-6)
        close(f"theta = {th}: sym", r["sym"], sy, 5.1e-5)
        close(f"theta = {th}: pred", r["pr"], pr, 5.1e-5)
        close(f"theta = {th}: lower bound gap x sum e_j^2", r["lo"], lo_, 5.1e-5)
        close(f"theta = {th}: upper bound", r["hi"], hi_, 5.1e-5)
        close(f"theta = {th}: perpendicular share", r["share"], sh, 5.1e-5)
    LAM = s4["LAM"]
    gap12 = LAM[0] - LAM[1]
    for r in s4["rows"]:
        r["iso"] = gap12 * (s4["D"] - 1) * r["sig_tot"]
        r["mix"] = r["th"] * s4["s_write"] + (1 - r["th"]) * (s4["D"] - 1) / s4["D"]
    close("max |measured share - mixture law|", max(abs(r["share"] - r["mix"]) for r in s4["rows"]), 0.0041, 5.1e-5)
    close("max |sym / pred - 1|", max(abs(r["sym"] / r["pr"] - 1) for r in s4["rows"]), 0.002, 0.0011)
    close("max |sigma_tot^2 / 0.02 - 1|", max(abs(r["sig_tot"] / s4["sig2"] - 1) for r in s4["rows"]), 0.009, 0.0006)
    ratios = [r["sym"] / r["iso"] for r in s4["rows"]]
    close("min risk / isotropic bound", min(ratios), 1.140, 0.0006)
    close("max risk / isotropic bound", max(ratios), 1.188, 0.0006)
    D["fig4"] = dict(sec1=s1, sec2=s2, sec3=s3, sec4=s4)

    D["meta"] = dict(key=sha(FW_PATH, MC_PATH, os.path.abspath(__file__)), seconds=time.time() - t_start)
    json.dump(D, open(OUT_PATH, "w"), default=float)
    say(f"\nall assertions passed, {time.time() - t_start:.0f} s")
    open(os.path.join(HERE, "figures_data_log.txt"), "w").write("\n".join(LOG) + "\n")
    return D


def stale():
    if not (os.path.exists(OUT_PATH) and os.path.exists(MC_PATH)):
        return True
    return json.load(open(OUT_PATH))["meta"]["key"] != sha(FW_PATH, MC_PATH, os.path.abspath(__file__))


def get():
    return build() if stale() else json.load(open(OUT_PATH))


if __name__ == "__main__":
    build()
    sys.exit(0)
