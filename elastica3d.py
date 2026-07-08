"""
elastica3d.py  --  3D Kirchhoff rod 空間エラスティカソルバー

Kirchhoff rod のつり合い方程式を数値積分し、
初期モーメントをシューティングで求める。

座標系:
    固定端 s=0 で棒は x 軸正方向に伸びる。
    R(0) の列は [d1, d2, d3] = [ey, ez, ex]。
    d3 が接線方向。

支配方程式（材料座標系）:
    r'(s) = R(s) e3
    R'(s) = R(s) hat(Omega(s))
    n_body'(s) = -Omega(s) × n_body(s)
    m_body'(s) = -Omega(s) × m_body(s) - e3 × n_body(s)

    Omega = (m1/A, m2/B, m3/C)

力の釣り合い（空間座標系、分布荷重なし）:
    N'(s) = 0      → N(s) = F_tip  (一定)
    M'(s) + r'(s) × N(s) = 0

    N(s) は s における内力: (s,L] が [0,s) に及ぼす力。
    自由端で N(L) = F_tip, M(L) = M_tip。

境界条件（片持ち棒）:
    s=0: r=(0,0,0), R=R0（d3=x軸方向）
    s=L: 先端荷重 F_tip, 先端モーメント M_tip
         m_body(L) = R(L)^T M_tip
"""

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import root

# 固定端の材料フレーム: d3=ex, d1=ey, d2=ez
R0_DEFAULT = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])


def hat(v: np.ndarray) -> np.ndarray:
    """3次元ベクトルの外積行列 (so(3) の hat map)。"""
    x, y, z = v
    return np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ])


def kirchhoff_ode(s: float, y: np.ndarray, A: float, B: float, C: float) -> np.ndarray:
    """
    Kirchhoff rod の材料座標系 ODE。

    状態ベクトル y (18変数):
        y[0:3]   = r(s)        中心線座標
        y[3:12]  = R(s).flat   材料フレーム (3x3)
        y[12:15] = m_body(s)   材料座標系の内部モーメント
        y[15:18] = n_body(s)   材料座標系の内力
    """
    R = y[3:12].reshape(3, 3)
    m = y[12:15]
    n = y[15:18]

    Omega = np.array([m[0] / A, m[1] / B, m[2] / C])
    e3 = np.array([0.0, 0.0, 1.0])

    r_prime = R @ e3
    R_prime = R @ hat(Omega)
    n_prime = -np.cross(Omega, n)
    m_prime = -np.cross(Omega, m) - np.cross(e3, n)

    dyds = np.zeros_like(y)
    dyds[0:3] = r_prime
    dyds[3:12] = R_prime.reshape(9)
    dyds[12:15] = m_prime
    dyds[15:18] = n_prime

    return dyds


def integrate_kirchhoff_rod(
    L: float,
    A: float,
    B: float,
    C: float,
    F_tip: np.ndarray,
    M_tip: np.ndarray,
    m0_body: np.ndarray,
    n_points: int = 1000,
) -> dict:
    """
    Kirchhoff rod を s=0 から s=L まで数値積分する。

    固定端の初期条件:
        r(0) = (0,0,0)
        R(0) = R0_DEFAULT  (d3 = x軸方向)
        n_body(0) = R0^T F_tip  (N(s) = F_tip が一定)
        m_body(0) = m0_body     (シューティングの未知量)
    """
    r0 = np.zeros(3)
    R0 = R0_DEFAULT.copy()

    # 内力は一定: N(s) = F_tip (空間座標系)
    n0_body = R0.T @ F_tip

    y0 = np.zeros(18)
    y0[0:3] = r0
    y0[3:12] = R0.reshape(9)
    y0[12:15] = m0_body
    y0[15:18] = n0_body

    s_eval = np.linspace(0.0, L, n_points)

    sol = solve_ivp(
        lambda s, y: kirchhoff_ode(s, y, A, B, C),
        (0.0, L),
        y0,
        t_eval=s_eval,
        rtol=1e-7,
        atol=1e-9,
        max_step=L / max(n_points // 20, 1),
    )

    y_arr = sol.y.T

    r_arr = y_arr[:, 0:3]
    R_arr = y_arr[:, 3:12].reshape(-1, 3, 3)
    m_body_arr = y_arr[:, 12:15]
    n_body_arr = y_arr[:, 15:18]

    Omega_arr = np.column_stack([
        m_body_arr[:, 0] / A,
        m_body_arr[:, 1] / B,
        m_body_arr[:, 2] / C,
    ])

    return {
        "s_arr": sol.t,
        "r_arr": r_arr,
        "R_arr": R_arr,
        "m_body_arr": m_body_arr,
        "n_body_arr": n_body_arr,
        "Omega_arr": Omega_arr,
        "kappa1_arr": Omega_arr[:, 0],
        "kappa2_arr": Omega_arr[:, 1],
        "omega_arr": Omega_arr[:, 2],
        "solve_ivp_success": sol.success,
        "solve_ivp_message": sol.message,
    }


def shooting_residual(
    m0_body: np.ndarray,
    L: float,
    A: float,
    B: float,
    C: float,
    F_tip: np.ndarray,
    M_tip: np.ndarray,
    n_points: int = 400,
) -> np.ndarray:
    """
    シューティング法の残差。

    自由端条件: m_body(L) = R(L)^T M_tip
    残差 = m_body(L) - R(L)^T M_tip
    """
    result = integrate_kirchhoff_rod(
        L=L, A=A, B=B, C=C,
        F_tip=F_tip, M_tip=M_tip,
        m0_body=m0_body,
        n_points=n_points,
    )

    mL_body = result["m_body_arr"][-1]
    RL = result["R_arr"][-1]

    target_mL_body = RL.T @ M_tip

    return mL_body - target_mL_body


def solve_3d_cantilever_shooting(
    L: float,
    A: float,
    B: float,
    C: float,
    F_tip: np.ndarray,
    M_tip: np.ndarray = None,
    n_points: int = 1000,
) -> dict:
    """
    3D片持ち棒のシューティング法ソルバー。

    未知量: m0_body = (m10, m20, m30)
    条件:   m_body(L) = R(L)^T M_tip
    """
    if M_tip is None:
        M_tip = np.zeros(3)

    F_tip = np.asarray(F_tip, dtype=float)
    M_tip = np.asarray(M_tip, dtype=float)

    R0 = R0_DEFAULT
    e3 = np.array([0.0, 0.0, 1.0])

    # n_body(0) = R0^T F_tip
    n0_body = R0.T @ F_tip

    # 初期推定（直線棒近似）:
    #   m_body(L) ≈ R0^T M_tip  (小変形なら R(L) ≈ R0)
    #   m_body'(s) ≈ -e3 × n_body
    #   m_body(0) ≈ m_body(L) + L * (e3 × n_body)
    m0_guess = R0.T @ M_tip + L * np.cross(e3, n0_body)

    # 軸圧縮の検出: n0_body[2] < 0 は d3 方向の圧縮力。
    # 直線解は常に平衡だが、P > P_cr では座屈解が存在する。
    # m0[1]（d2 軸まわり）に摂動 → κ2 → d1=y 方向に座屈。
    n_axial = n0_body[2]
    if n_axial < -1e-10:
        P_ax = abs(n_axial)
        P_cr = np.pi ** 2 * min(A, B) / (4.0 * L ** 2)
        if P_ax > P_cr * 0.5:
            m0_guess[1] -= 2.0 * np.sqrt(B * P_ax)

    n_shoot = max(200, n_points // 3)

    sol = root(
        shooting_residual,
        m0_guess,
        args=(L, A, B, C, F_tip, M_tip, n_shoot),
        method="hybr",
    )

    if sol.success:
        m0_body = sol.x
    else:
        m0_body = m0_guess

    result = integrate_kirchhoff_rod(
        L=L, A=A, B=B, C=C,
        F_tip=F_tip, M_tip=M_tip,
        m0_body=m0_body,
        n_points=n_points,
    )

    result["m0_body"] = m0_body
    result["m0_guess"] = m0_guess
    result["shooting_success"] = sol.success
    result["shooting_message"] = sol.message
    result["shooting_residual"] = shooting_residual(
        m0_body, L, A, B, C, F_tip, M_tip, n_shoot,
    )

    return result


def solve_3d_cantilever_modes(
    L: float,
    A: float,
    B: float,
    C: float,
    F_tip: np.ndarray,
    M_tip: np.ndarray = None,
    n_points: int = 1000,
    max_modes: int = 5,
) -> list:
    """
    複数の平衡モードを探索する。

    異なる初期推定でシューティングを繰り返し、
    エネルギーが異なる解を収集してエネルギー昇順で返す。
    """
    if M_tip is None:
        M_tip = np.zeros(3)
    F_tip = np.asarray(F_tip, dtype=float)
    M_tip = np.asarray(M_tip, dtype=float)

    R0 = R0_DEFAULT
    e3 = np.array([0.0, 0.0, 1.0])
    n0_body = R0.T @ F_tip
    base_guess = R0.T @ M_tip + L * np.cross(e3, n0_body)

    n_axial = n0_body[2]
    lateral_norm = np.linalg.norm(n0_body[:2])
    is_axial = n_axial < -1e-10 and lateral_norm < 0.01 * abs(n_axial)

    candidates = []

    if is_axial:
        P_ax = abs(n_axial)
        for k in range(1, max_modes * 3 + 1):
            scale = k * 2.0 * np.sqrt(B * P_ax)
            g = base_guess.copy()
            g[1] -= scale
            candidates.append(g)
    else:
        base_norm = np.linalg.norm(base_guess)
        if base_norm > 1e-10:
            for factor in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 13.0]:
                candidates.append(base_guess * factor)
        for mag in [1.0, 3.0, 6.0, 10.0, 20.0, 40.0]:
            for idx in [0, 1]:
                for sign in [-1, 1]:
                    g = base_guess.copy()
                    g[idx] += sign * mag
                    candidates.append(g)

    n_shoot = max(200, n_points // 3)
    solutions = []
    found_energies = []

    for m0_cand in candidates:
        try:
            sol = root(
                shooting_residual, m0_cand,
                args=(L, A, B, C, F_tip, M_tip, n_shoot),
                method="hybr",
            )
        except Exception:
            continue

        if not sol.success or np.linalg.norm(sol.fun) > 1e-6:
            continue

        m0_body = sol.x

        if is_axial and np.linalg.norm(m0_body) < 1e-6:
            continue

        res_q = integrate_kirchhoff_rod(
            L, A, B, C, F_tip, M_tip, m0_body, n_points=200,
        )
        e_q = compute_3d_elastic_energy(
            res_q["s_arr"], res_q["kappa1_arr"],
            res_q["kappa2_arr"], res_q["omega_arr"], A, B, C,
        )
        E = e_q["E_total"]

        is_dup = any(
            abs(E - ep) < max(1e-4, 1e-3 * max(abs(E), abs(ep)))
            for ep in found_energies
        )
        if is_dup:
            continue

        found_energies.append(E)

        result = integrate_kirchhoff_rod(
            L, A, B, C, F_tip, M_tip, m0_body, n_points,
        )
        energy = compute_3d_elastic_energy(
            result["s_arr"], result["kappa1_arr"],
            result["kappa2_arr"], result["omega_arr"], A, B, C,
        )

        result["m0_body"] = m0_body
        result["m0_guess"] = m0_cand.copy()
        result["shooting_success"] = True
        result["shooting_message"] = sol.message
        result["shooting_residual"] = sol.fun
        result["energy"] = energy
        result["E_total"] = energy["E_total"]

        solutions.append(result)

    solutions.sort(key=lambda r: r["E_total"])
    solutions = solutions[:max_modes]
    for i, s in enumerate(solutions):
        s["mode"] = i

    return solutions


def compute_3d_elastic_energy(
    s_arr: np.ndarray,
    kappa1_arr: np.ndarray,
    kappa2_arr: np.ndarray,
    omega_arr: np.ndarray,
    A: float,
    B: float,
    C: float,
) -> dict:
    """
    3D弾性エネルギーを後処理として評価する。

    E = (1/2) integral [ A*kappa1^2 + B*kappa2^2 + C*omega^2 ] ds
    """
    e_b1 = 0.5 * A * kappa1_arr ** 2
    e_b2 = 0.5 * B * kappa2_arr ** 2
    e_tw = 0.5 * C * omega_arr ** 2

    E_bend_1 = trapezoid(e_b1, s_arr)
    E_bend_2 = trapezoid(e_b2, s_arr)
    E_twist = trapezoid(e_tw, s_arr)

    return {
        "E_bend_1": E_bend_1,
        "E_bend_2": E_bend_2,
        "E_bend": E_bend_1 + E_bend_2,
        "E_twist": E_twist,
        "E_total": E_bend_1 + E_bend_2 + E_twist,
        "density_bend_1": e_b1,
        "density_bend_2": e_b2,
        "density_twist": e_tw,
    }
