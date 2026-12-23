# -*- coding: utf-8 -*-
"""
KERNEL: FUNKTIONALER_REALISMUS (v_min 2.0 / v_pure 2.0) – Python Toy Model [L2]
Author: Marc König | ORCID: 0009-0003-3517-4190
Copyright (c) 2026 Marc König. All rights reserved.
License: PolyForm Noncommercial License 1.0.0 (Non-Commercial Use Only)
License URL: https://polyformproject.org/licenses/noncommercial/1.0.0/
Commercial & AI/TDM Notice: Any commercial use, proprietary integration, or
commercial text/data mining (TDM) and AI training (opt-out pursuant to
Art. 4 EU DSM Directive / § 44b UrhG) requires a separate written license
from the author (contact via ORCID).

Simuliert das gekoppelte 3-Typen-Simplex-System dp/dt, dynamische Kopplungsrate
R(p_o, p_u), effektive Impedanz Z_M,eff, Perkolationsschwellen (p_krit, p_c,krit),
katalytische Aktivierung E_akt,eff, Stabilitätskuppel DOME E_bind,eff(xi),
DROP/COLLAPSE, Kinetischen Quench (sigma = 0), FALSIFY und COMPOSE (A ⊕ B).
"""

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt


# ==============================================================================
# [2] INSTANTIATE (Domain Injection) – Parameter-Container [L2]
# ==============================================================================
@dataclass
class WorldConstraints:
    name: str
    # Medium-, Valenz- & Impedanzparameter (L2-Ansatz)
    Z_0: float = 10.0
    beta: float = 2.0
    Cap: float = 10.0          # np.inf für unbegrenzte Kapazität
    alpha_o: float = 2.0       # Gewicht offene Valenz p_o
    alpha_u: float = 15.0      # Gewicht ungesättigte Valenz p_u (alpha_u >> alpha_o)
    Z_S: float = 4.5           # Interne Systemimpedanz
    match_tol: float = 2.5     # Numerische Toleranz für Z_S ≈ Z_M,eff

    # Zeitskalen-Hierarchie: tau_M < tau_S < tau_D < tau_L < tau_P
    tau_M: float = 1.0
    tau_S: float = 2.0
    tau_D: float = 5.0
    tau_L: float = 20.0
    tau_P: float = 200.0

    # Energetischer Existenzkorridor (A2_CORR / I2_BAND) & DOME
    E_akt_0: float = 1.5       # Basis-Aktivierungsbarriere
    gamma: float = 2.0         # Katalytische Absenkung durch p_u
    E_bind_0: float = 6.5      # Basis-Bindungsenergie
    Delta_int: float = 1.5     # Interne Stabilisierungsabsenkung Int(y)
    xi: float = 100.0          # DOME-Skalenparameter |∇Φ_grav|/a_IR (100 = Plateau)
    E_base: float = 1.5        # Thermisches Grundniveau
    E_scale_u: float = 10.0    # Kopplung von p_u an Umgebungsfluktuation E_env

    # Perkolationsschwellen & Simplex-Gleichgewicht (p_o, p_u, p_c)
    p_krit: float = 0.30       # Schwelle für p_o + p_u
    p_c_krit: float = 0.15     # Schwelle für p_c
    p_eq: tuple = (0.35, 0.25, 0.40)
    p_init: tuple = (0.35, 0.25, 0.40)

    # Dissipativer Fluss (A3_DISS / I3_FLOW), Rückkopplung (ΔMIX) & Grundrauschen (δX_0)
    X_drive: float = 1.5       # Treibender Gradient X (0.0 => konservativ / Quench)
    d_eH_dt_max: float = 2.0   # Maximaler Entropieexport |d_eS/dt|
    rho_S: float = 1.0         # Systemdichte im Medium
    k_fb: float = 0.05         # Stärke der bidirektionalen Rückkopplung S_n -> ΔMIX
    delta_X0: float = 0.012    # Irreduzibles Grundrauschen (δX_0 ≠ 0)

    # Zustandsraum-Kompression (A1_COMP & INFO_CORR)
    Omega_frei: float = 1e6
    Omega_geb: float = 1e3
    Omega_int: float = 50.0


# ==============================================================================
# L2-ANSATZ: Impedanzen, DOME, Perkolation & Simplex-Dynamik
# ==============================================================================
def compute_dome_binding(xi: float | np.ndarray, E_bind_0: float = 6.5, Delta_int: float = 1.5):
    """
    Zweiseitig begrenzte Stabilitätskuppel E_bind,eff(xi) [L2-Ansatz]:
    - IR-Flanke (xi << 1, Void): E_bind,eff -> 0 (Rückführung nach Ω_frei)
    - Halo-Rand (xi ~ O(1)): maximaler Gradient u_grad ∝ (∂_ln(xi) E_bind,eff)^2 > 0
    - Plateau (xi >> 1): Sättigung bei E_bind_0 + Delta_int (∇E_bind,eff -> 0)
    """
    E_cap = E_bind_0 + Delta_int
    E_bind_eff = E_cap * (xi / (1.0 + xi))
    dE_dlnxi = E_cap * (xi / ((1.0 + xi) ** 2))
    u_grad = dE_dlnxi ** 2
    return E_bind_eff, u_grad


def compute_impedances(p: np.ndarray, w: WorldConstraints):
    """Berechnet dynamisches R(p_o, p_u), Z_M, Z_M,eff, R_opt und prüft PERC."""
    p_o, p_u, p_c = p
    R = w.alpha_o * p_o + w.alpha_u * p_u

    if p_c > 0.0 and np.isfinite(w.Cap):
        R_opt = np.sqrt((w.Z_0 * w.Cap * p_c) / w.beta)
    else:
        R_opt = np.inf

    # PERC 1: (p_o + p_u <= p_krit) => Z_M -> inf
    if (p_o + p_u <= w.p_krit) or (R <= 1e-12):
        return R, np.inf, np.inf, R_opt, "PERC_FAIL (p_o + p_u <= p_krit)"

    Z_M = w.Z_0 / R

    # PERC 2: (p_c <= p_c,krit und Cap < inf) => Z_M,eff -> inf
    if (p_c <= w.p_c_krit) and np.isfinite(w.Cap):
        return R, Z_M, np.inf, R_opt, "PERC_FAIL (p_c <= p_c,krit)"

    if np.isfinite(w.Cap):
        Z_M_eff = Z_M + (w.beta * R) / (w.Cap * p_c)
    else:
        Z_M_eff = Z_M

    return R, Z_M, Z_M_eff, R_opt, "OK"


def system_feedback(sigma: float, w: WorldConstraints) -> np.ndarray:
    """
    F_sys(p, sigma, rho_S): Bidirektionale Rückkopplung S_n(σ > 0) => ΔMIX.
    Summe der Komponenten ist exakt 0 (Erhaltung auf dem Simplex).
    """
    if sigma <= 0.0:
        return np.zeros(3)
    shift = w.k_fb * sigma * w.rho_S
    return np.array([-0.5 * shift, +1.0 * shift, -0.5 * shift])


def project_to_simplex(p: np.ndarray) -> np.ndarray:
    """Hält p = (p_o, p_u, p_c) strikt im Bereich [0, 1] mit Summe 1."""
    p_clipped = np.clip(p, 0.0, 1.0)
    total = p_clipped.sum()
    return p_clipped / total if total > 0.0 else np.array([1.0 / 3.0] * 3)


# ==============================================================================
# KERNEL-SIMULATION: Axiome A1–A4, DROP, QUENCH_SCOPE & FALSIFY-Wächter
# ==============================================================================
def simulate_world(w: WorldConstraints, t_max: float = 20.0, dt: float = 0.05, seed: int = 42):
    rng = np.random.default_rng(seed)
    steps = int(t_max / dt)
    time_axis = np.linspace(0.0, t_max, steps)

    p = np.array(w.p_init, dtype=float)
    p_eq = np.array(w.p_eq, dtype=float)

    p_hist = np.zeros((steps, 3))
    Z_eff_hist = np.zeros(steps)
    E_env_hist = np.zeros(steps)
    I_em_hist = np.zeros(steps)
    alive_hist = np.zeros(steps, dtype=bool)

    alive = True
    drop_time = None
    status = "STABIL (kein DROP)"

    TIME_ok = (w.tau_M < w.tau_S < w.tau_D < w.tau_L < w.tau_P)
    quench_scope = (w.X_drive == 0.0) and (w.tau_S > w.tau_D) and (w.tau_L < w.tau_P)
    E_max_eff, _ = compute_dome_binding(w.xi, w.E_bind_0, w.Delta_int)

    for i, t in enumerate(time_axis):
        R, Z_M, Z_M_eff, R_opt, perc_status = compute_impedances(p, w)

        # A2_CORR: Katalytische Schwelle & Umgebungsfluktuation
        E_min_eff = w.E_akt_0 / (1.0 + w.gamma * p[1])
        E_env = w.E_base + w.E_scale_u * p[1]

        # A1_COMP & INFO_CORR
        I_em = np.log(w.Omega_frei / w.Omega_geb) if alive else 0.0
        INFO_CORR_ok = (1.0 < w.Omega_int < w.Omega_frei)

        # I2_BAND, MATCH, I3_FLOW
        I2_ok = (E_min_eff <= E_env < E_max_eff)
        MATCH_ok = np.isfinite(Z_M_eff) and (
            (1.0 / w.match_tol) <= (Z_M_eff / w.Z_S) <= w.match_tol
        )
        sigma = (w.X_drive ** 2) / Z_M_eff if (alive and np.isfinite(Z_M_eff)) else 0.0
        I3_ok = (sigma >= 0.0) and (w.d_eH_dt_max >= sigma)

        # QUENCH_SCOPE (v2.0): (tau_S > tau_D ∧ sigma == 0) => Metastable_Freeze (¬FALSIFY)
        if alive and quench_scope and I2_ok and MATCH_ok and INFO_CORR_ok:
            status = "METASTABLE_FREEZE (Quench, σ = 0, ¬FALSIFY)"
        elif alive:
            # DROP / COLLAPSE: ¬(I2 ∧ MATCH ∧ TIME ∧ I3 ∧ INFO_CORR) ∨ (I -> 0)
            if not (I2_ok and MATCH_ok and TIME_ok and I3_ok and INFO_CORR_ok and I_em > 0.0):
                alive = False
                drop_time = t
                reasons = []
                if perc_status != "OK":
                    reasons.append(perc_status)
                elif not MATCH_ok:
                    reasons.append(f"MATCH_FAIL (Z_M,eff={Z_M_eff:.2f})")
                if not I2_ok:
                    reasons.append(f"E_bind,eff-break (E_env={E_env:.2f} >= {E_max_eff:.2f})")
                if not TIME_ok:
                    reasons.append("TIME_FAIL")
                if not I3_ok:
                    reasons.append("I3_EXPORT_FAIL")
                status = " | ".join(reasons)
                sigma = 0.0
                I_em = 0.0

        # [3] FALSIFY-Wächter [L1] (gilt strikt nur für dissipative Systeme σ > 0)
        falsify_triggered = (
            alive and (sigma > 0.0) and (
                (not I2_ok) or
                (w.tau_S > w.tau_D) or
                (w.tau_M > w.tau_D) or
                (w.tau_P <= w.tau_L) or
                (not np.isfinite(Z_M_eff))
            )
        )
        if falsify_triggered:
            raise RuntimeError(f"FALSIFY ausgelöst bei t={t:.2f} in '{w.name}'!")

        p_hist[i] = p
        Z_eff_hist[i] = Z_M_eff
        E_env_hist[i] = E_env
        I_em_hist[i] = I_em
        alive_hist[i] = alive

        # Simplex-Update: dp/dt = -(p - p_eq)/tau_M + F_sys + xi(delta_X0)
        relax = -(p - p_eq) / w.tau_M
        fb = system_feedback(sigma, w) if alive else np.zeros(3)
        noise = rng.normal(0.0, w.delta_X0, size=3)
        noise -= noise.mean()

        p = project_to_simplex(p + (relax + fb) * dt + noise * np.sqrt(dt))

    return {
        "name": w.name,
        "t": time_axis,
        "p": p_hist,
        "Z_eff": Z_eff_hist,
        "E_env": E_env_hist,
        "I_em": I_em_hist,
        "alive": alive_hist,
        "drop_time": drop_time,
        "status": status,
    }


# ==============================================================================
# COMPOSE-PRÜFUNG (v2.0): Stable(A ⊕ B) & Open(A ⊕ B)
# ==============================================================================
def check_compose(
    dE_bind: float,
    dE_int: float,
    dE_cost: float,
    tau_S_AB: float,
    tau_D: float,
    sigma_AB: float,
    d_eH_dt_max: float,
    Omega_int_AB: float,
    Omega_0: float,
) -> str:
    """Prüft Stable(A ⊕ B) und Open(A ⊕ B) gemäß Kernel v_min 2.0."""
    energy_ok = (dE_bind + dE_int) > dE_cost
    time_and_flow_ok = (tau_S_AB < tau_D) and (d_eH_dt_max >= sigma_AB)
    if not (energy_ok and time_and_flow_ok):
        return "UNSTABLE (Energie-, Zeit- oder Entropieexport-Bedingung verletzt)"
    if Omega_int_AB <= 1.05:
        return "STABLE, aber CLOSED ISLAND (Ω_int -> 1, Arity 0)"
    if Omega_int_AB >= 0.5 * Omega_0:
        return "BOUNDARY DISSOLUTION (Ω_int -> Ω_0, I_em -> 0 => COLLAPSE)"
    return "OPEN & STABLE (A ⊕ B erfolgreich emergiert)"


# ==============================================================================
# HAUPTPROGRAMM: 4+1 Regime & DOME ausführen und visualisieren
# ==============================================================================
if __name__ == "__main__":
    regimes = [
        WorldConstraints(
            name="1. Stabile Stabilitätsinsel (Open)",
            p_init=(0.35, 0.25, 0.40),
            p_eq=(0.35, 0.25, 0.40),
            tau_M=1.0,
        ),
        WorldConstraints(
            name="2. Perkolations-Kollaps (p_o + p_u <= p_krit)",
            p_init=(0.30, 0.20, 0.50),
            p_eq=(0.10, 0.10, 0.80),   # Medium erstarrt in p_c
            tau_M=1.5,
        ),
        WorldConstraints(
            name="3. Kapazitäts-Überlastung (p_c <= p_c,krit)",
            p_init=(0.35, 0.25, 0.40),
            p_eq=(0.60, 0.30, 0.10),   # Hoher offener Fluss, Puffer p_c bricht weg
            tau_M=1.5,
        ),
        WorldConstraints(
            name="4. Bindungsbruch (p_u hoch => E_bind,eff-break)",
            p_init=(0.35, 0.25, 0.40),
            p_eq=(0.05, 0.75, 0.20),   # p_u steigt stark, p_c bleibt > 0.15
            tau_M=1.5,
        ),
        WorldConstraints(
            name="5. Kinetischer Quench (σ = 0, τ_S > τ_D)",
            p_init=(0.35, 0.25, 0.40),
            p_eq=(0.35, 0.25, 0.40),
            tau_M=1.5,
            tau_S=8.0,                 # τ_S > τ_D (= 5.0)
            X_drive=0.0,               # Konservativer Limes σ = 0 => Freeze, ¬FALSIFY
        ),
    ]

    results = [simulate_world(w) for w in regimes]

    # 1. Text-Auswertung
    print("=" * 92)
    print("SIMULATIONSERGEBNISSE – KERNEL v_min 2.0 (4+1 REGIME | FALSIFY-WÄCHTER AKTIV)")
    print("=" * 92)
    for res in results:
        t_str = f"t = {res['drop_time']:.2f}" if res["drop_time"] is not None else "—"
        print(f"{res['name']:<48} | DROP: {t_str:<10} | {res['status']}")

    print("\n" + "=" * 92)
    print("COMPOSE-BEISPIELTESTS (A ⊕ B)")
    print("=" * 92)
    print("Fall A (Open & Stable): ", check_compose(4.0, 1.5, 3.0, 3.0, 5.0, 0.8, 2.0, 40.0, 1e6))
    print("Fall B (Closed Island): ", check_compose(5.0, 2.0, 3.0, 3.0, 5.0, 0.0, 2.0, 1.01, 1e6))
    print("Fall C (Auflösung):     ", check_compose(4.0, 1.5, 3.0, 3.0, 5.0, 0.8, 2.0, 8e5, 1e6))
    print("Fall D (Energie-Fail):  ", check_compose(1.0, 0.5, 3.0, 3.0, 5.0, 0.8, 2.0, 40.0, 1e6))

    # 2. Grafische Darstellung (2x3 Grid: 5 Regime + DOME-Stabilitätskuppel)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, res in zip(axes.flat[:5], results):
        t = res["t"]
        ax.plot(t, res["p"][:, 0], label="p_o", lw=2)
        ax.plot(t, res["p"][:, 1], label="p_u", lw=2)
        ax.plot(t, res["p"][:, 2], label="p_c", lw=2)
        ax.axhline(0.15, color="gray", ls=":", lw=1, label="p_c,krit (0.15)")

        if res["drop_time"] is not None:
            ax.axvline(res["drop_time"], color="crimson", ls="--", lw=1.8, label="DROP")

        ax.set_title(f"{res['name']}\n[{res['status']}]", fontsize=8.8)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Zeit t")
        ax.set_ylabel("Simplex-Anteil p_i")
        ax.grid(alpha=0.25)

    axes[0, 0].legend(loc="upper right", fontsize=7.8)

    # Panel 6: DOME-Stabilitätskuppel E_bind,eff(xi) & Grenzflächenenergie u_grad
    ax_dome = axes[1, 2]
    xi_grid = np.logspace(-2, 2, 300)
    E_dome, u_grad = compute_dome_binding(xi_grid)
    ax_dome.semilogx(xi_grid, E_dome, color="navy", lw=2.2, label="E_bind,eff(ξ)")
    ax_dome.semilogx(xi_grid, u_grad, color="darkorange", ls="--", lw=2.0, label="u_grad ∝ (∂E/∂ln ξ)²")
    ax_dome.axvline(1.0, color="gray", ls=":", lw=1.2, label="Halo-Rand ξ = 1")
    ax_dome.set_title("6. DOME-Stabilitätskuppel\n[Void (ξ≪1) | Halo (ξ~1) | Plateau (ξ≫1)]", fontsize=8.8)
    ax_dome.set_xlabel("Skalenparameter ξ = |∇Φ_grav| / a_IR")
    ax_dome.set_ylabel("Energie / Gradientendichte [a.u.]")
    ax_dome.grid(alpha=0.25)
    ax_dome.legend(loc="upper left", fontsize=7.8)

    plt.suptitle("Funktionaler Realismus (v_min 2.0) – 4+1 Dynamische Regime & DOME", fontsize=13)
    plt.tight_layout()
    plt.show()
