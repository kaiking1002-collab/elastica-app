"""
elastica2d.py  --  2D Euler Elastica 計算関数群

支配方程式: EI * psi'' + P * sin(psi + alpha) = 0
楕円積分パラメータ p によるモード分離求解。
"""

import numpy as np
from scipy import special
from scipy.integrate import cumulative_trapezoid, solve_ivp, trapezoid
from scipy.optimize import brentq


def solve_p_for_mode(
    P: float, alpha: float, L: float, EI: float, mode: int
) -> "float | None":
    """
    モード n のエラスティカの楕円積分パラメータ p を求める。

    モード方程式: (2n+1)*K(p) - F(phi_lower, p^2) = L*sqrt(P/EI) = q

    p->1 安定性のため m1=1-p^2 でパラメータ化し ellipkm1(m1) を使用。
    """
    q = L * np.sqrt(max(P / EI, 0.0))
    if q < 1e-15:
        return None

    eps = 1e-9
    p_min_bound = abs(float(np.sin(alpha / 2.0))) + eps
    p_min_bound = min(p_min_bound, 1.0 - 2 * eps)

    m1_upper = min((1.0 - p_min_bound) * (1.0 + p_min_bound), 1.0 - 1e-14)
    coeff = 2 * mode + 1
    m1_lower = max(np.exp(-2.0 * (q / coeff + 3.0)), 1.0e-300)

    sin_a2 = float(np.sin(alpha / 2.0))

    def H_m1(m1v: float) -> float:
        pv = float(np.sqrt(max(1.0 - m1v, 0.0)))
        if abs(sin_a2) < 1e-15:
            phi_lo = 0.0
        elif pv < 1e-15:
            return np.inf
        else:
            phi_lo = float(np.arcsin(np.clip(sin_a2 / pv, -1.0, 1.0)))
        Kval = float(special.ellipkm1(m1v))
        Fval = float(special.ellipkinc(phi_lo, 1.0 - m1v))
        return coeff * Kval - Fval - q

    try:
        h_lo = H_m1(m1_lower)
        h_hi = H_m1(m1_upper)
        if not (np.isfinite(h_lo) and np.isfinite(h_hi)):
            return None
        if h_lo * h_hi >= 0:
            return None
        m1_sol = brentq(H_m1, m1_lower, m1_upper, xtol=1e-300, rtol=1e-10)
        p_analytic = float(np.sqrt(max(1.0 - m1_sol, 0.0)))
        return p_analytic if p_analytic > 1e-10 else None
    except Exception:
        return None


def compute_mode_shape(
    P: float, alpha: float, L: float, EI: float,
    p_analytic: float, n: int = 1000,
) -> dict:
    """
    解析解（Jacobi楕円関数）でエラスティカ形状を計算する。

    Returns
    -------
    dict with s_arr, psi_arr, x_arr, y_arr, kappa_arr, psi0_val
    """
    m_param = min(float(p_analytic ** 2), 1.0 - 1e-15)
    phi_lo = float(np.arcsin(
        np.clip(np.sin(alpha / 2.0) / max(p_analytic, 1e-15), -1.0, 1.0)
    ))
    F_lo = float(special.ellipkinc(phi_lo, m_param))
    q = float(np.sqrt(max(P / EI, 0.0))) * L

    s_arr = np.linspace(0.0, L, n)
    u_arr = s_arr / L
    F_args = F_lo + q * u_arr

    sn_v, cn_v, dn_v, _ = special.ellipj(F_args, m_param)

    sin_half = np.clip(p_analytic * sn_v, -1.0, 1.0)
    psi_arr = 2.0 * np.arcsin(sin_half) - alpha

    kappa_arr = 2.0 * float(np.sqrt(max(P / EI, 0.0))) * p_analytic * cn_v

    x_arr = cumulative_trapezoid(np.cos(psi_arr), s_arr, initial=0.0)
    y_arr = cumulative_trapezoid(np.sin(psi_arr), s_arr, initial=0.0)

    return {
        "s_arr": s_arr,
        "psi_arr": psi_arr,
        "x_arr": x_arr,
        "y_arr": y_arr,
        "kappa_arr": kappa_arr,
        "psi0_val": float(psi_arr[-1]),
    }


def compute_bending_energy(
    kappa_arr: np.ndarray, s_arr: np.ndarray, EI: float
) -> tuple:
    """
    曲げエネルギー E_bend = (EI/2) * integral_0^L kappa(s)^2 ds を計算する。

    Returns
    -------
    (E_bend, E_cumulative)
    """
    integrand = kappa_arr ** 2
    E_cumulative = 0.5 * EI * cumulative_trapezoid(integrand, s_arr, initial=0.0)
    E_bend = 0.5 * EI * float(trapezoid(integrand, s_arr))
    return E_bend, E_cumulative


def compute_external_work_and_potential(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    E_bend: float,
    P: float,
    alpha_deg: float,
    L: float,
) -> dict:
    """
    端点荷重による外力仕事と全ポテンシャルエネルギーを計算する。

    Parameters
    ----------
    x_arr, y_arr : np.ndarray
        2Dエラスティカ中心線座標
    E_bend : float
        曲げエネルギー
    P : float
        荷重の大きさ
    alpha_deg : float
        荷重角度 [deg]
    L : float
        未変形時の棒長

    Returns
    -------
    dict
        Fx, Fy,
        xL, yL,
        dxL, dyL,
        W_ext,
        Pi_total,
        W_ext_rel,
        Pi_rel
    """
    alpha = np.deg2rad(alpha_deg)

    Fx = -P * np.cos(alpha)
    Fy = P * np.sin(alpha)

    xL = float(x_arr[-1])
    yL = float(y_arr[-1])

    dxL = xL - L
    dyL = yL

    W_ext = Fx * xL + Fy * yL
    Pi_total = E_bend - W_ext

    W_ext_rel = Fx * dxL + Fy * dyL
    Pi_rel = E_bend - W_ext_rel

    return {
        "Fx": Fx,
        "Fy": Fy,
        "xL": xL,
        "yL": yL,
        "dxL": dxL,
        "dyL": dyL,
        "W_ext": W_ext,
        "Pi_total": Pi_total,
        "W_ext_rel": W_ext_rel,
        "Pi_rel": Pi_rel,
    }


def compute_elastica_modes_by_P(
    P: float, alpha_deg: float, L: float, EI: float, max_mode: int = 4
) -> list:
    """
    P, alpha, L, EI に対してモード n=0..max_mode の全エラスティカを計算する。
    """
    alpha = np.deg2rad(alpha_deg)
    results = []

    for mode in range(max_mode + 1):
        p = solve_p_for_mode(P, alpha, L, EI, mode)
        if p is not None:
            shape = compute_mode_shape(P, alpha, L, EI, p)
            phi_lower = float(np.arcsin(
                np.clip(np.sin(alpha / 2.0) / max(p, 1e-15), -1.0, 1.0)
            ))
            kappa0 = 2.0 * p * float(np.sqrt(max(P / EI, 0.0))) * np.cos(phi_lower)
            E_bend, E_cum = compute_bending_energy(
                shape["kappa_arr"], shape["s_arr"], EI
            )
            potential = compute_external_work_and_potential(
                x_arr=shape["x_arr"],
                y_arr=shape["y_arr"],
                E_bend=E_bend,
                P=P,
                alpha_deg=alpha_deg,
                L=L,
            )
            results.append({
                "mode": mode,
                "found": True,
                "p": p,
                "m": p ** 2,
                "kappa0": kappa0,
                "E_bend": E_bend,
                "E_cum": E_cum,
                "Fx": potential["Fx"],
                "Fy": potential["Fy"],
                "xL": potential["xL"],
                "yL": potential["yL"],
                "dxL": potential["dxL"],
                "dyL": potential["dyL"],
                "W_ext": potential["W_ext"],
                "Pi_total": potential["Pi_total"],
                "W_ext_rel": potential["W_ext_rel"],
                "Pi_rel": potential["Pi_rel"],
                **shape,
            })
        else:
            results.append({
                "mode": mode,
                "found": False,
                "p": None,
                "m": None,
                "kappa0": None,
                "E_bend": None,
                "E_cum": None,
                "Fx": None,
                "Fy": None,
                "xL": None,
                "yL": None,
                "dxL": None,
                "dyL": None,
                "W_ext": None,
                "Pi_total": None,
                "W_ext_rel": None,
                "Pi_rel": None,
                "s_arr": None,
                "psi_arr": None,
                "x_arr": None,
                "y_arr": None,
                "kappa_arr": None,
                "psi0_val": None,
            })

    return results


def compute_elastica(P: float, alpha_deg: float, L: float, EI: float, n: int = 1000):
    """
    v2 互換: モード 0 の解を返す。
    楕円積分法で見つからない場合はシューティング法にフォールバック。
    """
    alpha = np.deg2rad(alpha_deg)

    def ode(s, y):
        return [y[1], -(P / EI) * np.sin(alpha + y[0])]

    p_analytic = solve_p_for_mode(P, alpha, L, EI, 0)
    found = p_analytic is not None

    if found:
        shape = compute_mode_shape(P, alpha, L, EI, p_analytic, n=n)
        s_arr = shape["s_arr"]
        psi_arr = shape["psi_arr"]
        x_arr = shape["x_arr"]
        y_arr = shape["y_arr"]
        kappa_arr = shape["kappa_arr"]
        psi0_val = shape["psi0_val"]
        p = p_analytic
        m = p ** 2
    else:
        def psi_prime_at_L(kappa0: float) -> float:
            sol = solve_ivp(ode, [0, L], [0.0, kappa0],
                            method="RK45", t_eval=[L], max_step=L / 60)
            return float(sol.y[1, -1])

        kappa0_est = P * L * np.sin(alpha) / EI
        sign_k = np.sign(kappa0_est) if abs(kappa0_est) > 1e-9 else 1.0
        kappa_max = max(abs(kappa0_est) * 5.0, 5.0 * P * L / EI, 3.0)
        kappa_scan = np.linspace(sign_k * 1e-3, sign_k * kappa_max, 300)
        vals = np.array([psi_prime_at_L(k) for k in kappa_scan])
        sc = [i for i in range(len(vals) - 1) if vals[i] * vals[i + 1] < 0]

        kappa0_sol = kappa0_est
        if sc:
            try:
                kappa0_sol = brentq(psi_prime_at_L,
                                    kappa_scan[sc[0]], kappa_scan[sc[0] + 1],
                                    xtol=1e-7)
                found = True
            except Exception:
                pass

        s_arr = np.linspace(0.0, L, n)
        sol = solve_ivp(ode, [0, L], [0.0, kappa0_sol],
                        method="RK45", t_eval=s_arr, max_step=L / 200)
        psi_arr = sol.y[0]
        kappa_arr = sol.y[1]
        x_arr = cumulative_trapezoid(np.cos(psi_arr), s_arr, initial=0.0)
        y_arr = cumulative_trapezoid(np.sin(psi_arr), s_arr, initial=0.0)
        psi0_val = float(psi_arr[-1])
        p = float(np.sqrt(np.clip((1.0 - np.cos(alpha + psi0_val)) / 2.0,
                                   1e-6, 0.9999)))
        m = p ** 2

    return s_arr, psi_arr, x_arr, y_arr, kappa_arr, p, m, psi0_val, found


def compute_elliptic_integrals():
    m = np.linspace(0.0, 0.999, 600)
    K = special.ellipk(m)
    E = special.ellipe(m)
    return m, K, E


def compute_jacobi(m_val: float):
    m_safe = min(max(m_val, 0.0), 0.9999)
    K = special.ellipk(m_safe)
    u = np.linspace(0.0, 4.0 * K, 800)
    sn, cn, dn, _ = special.ellipj(u, m_safe)
    return u, sn, cn, dn
