"""
ui_3d.py  --  3D Elastica Tool の Streamlit UI

Kirchhoff rod のつり合い方程式を直接解いて、
空間エラスティカの中心線 r(s) と材料フレーム R(s) を求める。
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from elastica3d import (
    compute_3d_elastic_energy,
    solve_3d_cantilever_shooting,
)

DEFAULT_CAMERA = dict(
    eye=dict(x=0, y=0, z=2.5),
    up=dict(x=0, y=1, z=0),
    center=dict(x=0, y=0, z=0),
    projection=dict(type="orthographic"),
)


def render_3d_dna_rod_tool():
    """3D Elastica Tool のメイン描画関数。"""

    st.title("3D Elastica Tool")

    st.info(
        "**注意:** この3D Elastica Toolは、Kirchhoff rod のつり合い方程式を数値積分し、"
        "初期モーメントをシューティングで求める空間エラスティカモデルです。\n\n"
        "2Dツールのような閉じた楕円関数解をそのまま使うのではなく、"
        "2D計算と同じ「未知パラメータを決め、曲率・ねじれを求め、積分で形状を復元する」"
        "という手順を3Dに拡張しています。\n\n"
        "エネルギーは、得られた平衡形状に対する後処理として評価します。"
    )

    # ─── 2Dとの対応表 ────────────────────────────────────────────────────
    st.markdown("#### 2D / 3D の対応")
    col_2d, col_3d = st.columns(2)
    with col_2d:
        st.markdown(
            "**2D Elastica**\n"
            "- 未知パラメータ: p\n"
            "- 局所変数: ψ(s), κ(s)\n"
            "- 復元: r(s) = (x(s), y(s))"
        )
    with col_3d:
        st.markdown(
            "**3D Elastica**\n"
            "- 未知パラメータ: m₀ = (m₁₀, m₂₀, m₃₀)\n"
            "- 局所変数: Ω(s) = (κ₁, κ₂, ω)\n"
            "- 復元: R(s), r(s) = (x(s), y(s), z(s))"
        )

    st.markdown("---")

    # ─── サイドバー ───────────────────────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.header("3D パラメータ")

    L_3d = st.sidebar.number_input(
        "L（長さ）[m]", min_value=0.01, max_value=100.0,
        value=3.0, step=0.1, format="%.3f",
        key="3d_L",
    )
    A_3d = st.sidebar.number_input(
        "A（κ₁ 曲げ剛性）[N·m²]",
        min_value=0.01, max_value=10000.0,
        value=1.0, step=0.1, format="%.3f",
        key="3d_A",
    )
    B_3d = st.sidebar.number_input(
        "B（κ₂ 曲げ剛性）[N·m²]",
        min_value=0.01, max_value=10000.0,
        value=1.0, step=0.1, format="%.3f",
        key="3d_B",
    )
    C_3d = st.sidebar.number_input(
        "C（ねじり剛性）[N·m²]",
        min_value=0.01, max_value=10000.0,
        value=1.0, step=0.1, format="%.3f",
        key="3d_C",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("先端荷重")

    Fx = st.sidebar.number_input(
        "Fx [N]", min_value=-1000.0, max_value=1000.0,
        value=0.0, step=0.1, format="%.3f", key="3d_Fx",
    )
    Fy = st.sidebar.number_input(
        "Fy [N]", min_value=-1000.0, max_value=1000.0,
        value=-0.5, step=0.1, format="%.3f", key="3d_Fy",
        help="負 = 下向き（2D α=90° 相当）",
    )
    Fz = st.sidebar.number_input(
        "Fz [N]", min_value=-1000.0, max_value=1000.0,
        value=0.0, step=0.1, format="%.3f", key="3d_Fz",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("先端モーメント")

    Mx = st.sidebar.number_input(
        "Mx [N·m]", min_value=-1000.0, max_value=1000.0,
        value=0.0, step=0.1, format="%.3f", key="3d_Mx",
    )
    My = st.sidebar.number_input(
        "My [N·m]", min_value=-1000.0, max_value=1000.0,
        value=0.0, step=0.1, format="%.3f", key="3d_My",
    )
    Mz = st.sidebar.number_input(
        "Mz [N·m]", min_value=-1000.0, max_value=1000.0,
        value=0.0, step=0.1, format="%.3f", key="3d_Mz",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("3D 表示設定")

    n_points = st.sidebar.slider(
        "離散点数", 200, 2000, 1000, step=100, key="3d_npoints",
    )
    frame_stride = st.sidebar.slider(
        "材料フレーム表示間隔", 5, 100, 20, step=5, key="3d_stride",
    )
    arrow_len = st.sidebar.slider(
        "フレーム矢印の長さ", 0.05, 2.0, 0.3, step=0.05, key="3d_arrow_len",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**座標系**  \n"
        "固定端: 原点, 棒は x 正方向  \n"
        "d₁ = y, d₂ = z, d₃ = x（接線）  \n"
        "Fy < 0: 下向き荷重（2D α=90° 相当）"
    )

    # ─── 計算 ────────────────────────────────────────────────────────────
    F_tip = np.array([Fx, Fy, Fz])
    M_tip = np.array([Mx, My, Mz])

    F_norm = np.linalg.norm(F_tip)
    M_norm = np.linalg.norm(M_tip)

    if F_norm < 1e-15 and M_norm < 1e-15:
        st.warning("先端荷重・先端モーメントがともにゼロです。直線棒になります。")

    with st.spinner("Kirchhoff rod を求解中..."):
        result = solve_3d_cantilever_shooting(
            L=L_3d, A=A_3d, B=B_3d, C=C_3d,
            F_tip=F_tip, M_tip=M_tip,
            n_points=n_points,
        )

    # シューティング結果の表示
    if result["shooting_success"]:
        residual_norm = np.linalg.norm(result["shooting_residual"])
        st.success(
            f"シューティング収束: 残差 ||r|| = {residual_norm:.2e}"
        )
    else:
        residual_norm = np.linalg.norm(result["shooting_residual"])
        st.error(
            f"シューティング未収束: {result['shooting_message']}\n\n"
            f"残差 ||r|| = {residual_norm:.2e}\n\n"
            "荷重が大きすぎるか、パラメータの組み合わせが不適切な可能性があります。"
            "表示は初期推定 m₀ での結果です。"
        )

    # ─── シューティング詳細 ──────────────────────────────────────────────
    with st.expander("シューティング詳細"):
        col_m0g, col_m0s, col_res = st.columns(3)
        with col_m0g:
            st.markdown("**初期推定 m₀_guess**")
            m0g = result["m0_guess"]
            st.text(f"m10 = {m0g[0]:.6f}\nm20 = {m0g[1]:.6f}\nm30 = {m0g[2]:.6f}")
        with col_m0s:
            st.markdown("**求解結果 m₀**")
            m0 = result["m0_body"]
            st.text(f"m10 = {m0[0]:.6f}\nm20 = {m0[1]:.6f}\nm30 = {m0[2]:.6f}")
        with col_res:
            st.markdown("**残差ベクトル**")
            res = result["shooting_residual"]
            st.text(f"r1 = {res[0]:.2e}\nr2 = {res[1]:.2e}\nr3 = {res[2]:.2e}")

        st.markdown(f"**IVP ソルバ:** {'成功' if result['solve_ivp_success'] else '失敗'} "
                    f"— {result['solve_ivp_message']}")

    # ─── データ取得 ──────────────────────────────────────────────────────
    s_arr = result["s_arr"]
    r_arr = result["r_arr"]
    R_arr = result["R_arr"]
    kappa1_arr = result["kappa1_arr"]
    kappa2_arr = result["kappa2_arr"]
    omega_arr = result["omega_arr"]

    # エネルギー計算
    energy = compute_3d_elastic_energy(
        s_arr, kappa1_arr, kappa2_arr, omega_arr,
        A_3d, B_3d, C_3d,
    )

    # ─── 3D可視化 ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 3D 中心線と材料フレーム")

    fig_3d = go.Figure()

    # 中心線
    fig_3d.add_trace(go.Scatter3d(
        x=r_arr[:, 0],
        y=r_arr[:, 1],
        z=r_arr[:, 2],
        mode="lines",
        line=dict(width=6, color="#1f77b4"),
        name="centerline r(s)",
    ))

    # 材料フレーム
    d1_x, d1_y, d1_z = [], [], []
    d2_x, d2_y, d2_z = [], [], []
    d3_x, d3_y, d3_z = [], [], []

    for i in range(0, len(s_arr), frame_stride):
        origin = r_arr[i]
        d1 = R_arr[i, :, 0] * arrow_len
        d2 = R_arr[i, :, 1] * arrow_len
        d3 = R_arr[i, :, 2] * arrow_len

        d1_x.extend([origin[0], origin[0] + d1[0], None])
        d1_y.extend([origin[1], origin[1] + d1[1], None])
        d1_z.extend([origin[2], origin[2] + d1[2], None])

        d2_x.extend([origin[0], origin[0] + d2[0], None])
        d2_y.extend([origin[1], origin[1] + d2[1], None])
        d2_z.extend([origin[2], origin[2] + d2[2], None])

        d3_x.extend([origin[0], origin[0] + d3[0], None])
        d3_y.extend([origin[1], origin[1] + d3[1], None])
        d3_z.extend([origin[2], origin[2] + d3[2], None])

    fig_3d.add_trace(go.Scatter3d(
        x=d1_x, y=d1_y, z=d1_z,
        mode="lines", line=dict(width=3, color="red"),
        name="d₁ (red)",
    ))
    fig_3d.add_trace(go.Scatter3d(
        x=d2_x, y=d2_y, z=d2_z,
        mode="lines", line=dict(width=3, color="blue"),
        name="d₂ (blue)",
    ))
    fig_3d.add_trace(go.Scatter3d(
        x=d3_x, y=d3_y, z=d3_z,
        mode="lines", line=dict(width=3, color="green"),
        name="d₃ (green)",
    ))

    # 固定端・自由端
    fig_3d.add_trace(go.Scatter3d(
        x=[r_arr[0, 0]], y=[r_arr[0, 1]], z=[r_arr[0, 2]],
        mode="markers",
        marker=dict(size=3, color="green", symbol="circle"),
        name="固定端 (s=0)",
    ))
    fig_3d.add_trace(go.Scatter3d(
        x=[r_arr[-1, 0]], y=[r_arr[-1, 1]], z=[r_arr[-1, 2]],
        mode="markers",
        marker=dict(size=3, color="red", symbol="diamond"),
        name="自由端 (s=L)",
    ))

    # 荷重ベクトル表示
    if F_norm > 1e-15:
        tip = r_arr[-1]
        f_dir = F_tip / F_norm
        f_vis_len = min(L_3d * 0.2, arrow_len * 3)
        fig_3d.add_trace(go.Scatter3d(
            x=[tip[0], tip[0] + f_dir[0] * f_vis_len],
            y=[tip[1], tip[1] + f_dir[1] * f_vis_len],
            z=[tip[2], tip[2] + f_dir[2] * f_vis_len],
            mode="lines+markers",
            line=dict(width=5, color="orange"),
            marker=dict(size=[0, 6], color="orange", symbol="diamond"),
            name=f"F_tip ({Fx:.2f}, {Fy:.2f}, {Fz:.2f})",
        ))

    fig_3d.update_layout(
        title=f"3D Elastica  |  L={L_3d}, A={A_3d}, B={B_3d}, C={C_3d}  |  "
              f"F=({Fx}, {Fy}, {Fz})",
        scene=dict(
            xaxis_title="x [m]",
            yaxis_title="y [m]",
            zaxis_title="z [m]",
            aspectmode="data",
            camera=DEFAULT_CAMERA,
        ),
        height=600,
        legend=dict(x=0.01, y=0.99),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.0, xanchor="left",
                y=1.08, yanchor="top",
                buttons=[
                    dict(
                        label="↩ ビューリセット",
                        method="relayout",
                        args=[{"scene.camera": DEFAULT_CAMERA}],
                    ),
                ],
            ),
        ],
    )
    st.plotly_chart(fig_3d, use_container_width=True)

    # ─── 自由端情報 ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 自由端の状態")
    r_tip = r_arr[-1]
    col_t1, col_t2, col_t3 = st.columns(3)
    col_t1.metric("x(L) [m]", f"{r_tip[0]:.4f}")
    col_t2.metric("y(L) [m]", f"{r_tip[1]:.4f}")
    col_t3.metric("z(L) [m]", f"{r_tip[2]:.4f}")

    # ─── 曲率・ねじれグラフ ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 曲率・ねじれ分布  Ω(s) = (κ₁, κ₂, ω)")

    kappa_mag = np.sqrt(kappa1_arr**2 + kappa2_arr**2)

    fig_curv = make_subplots(
        rows=2, cols=2,
        subplot_titles=("κ₁(s) [1/m]", "κ₂(s) [1/m]", "ω(s) [rad/m]", "|κ|(s) [1/m]"),
        vertical_spacing=0.15,
        horizontal_spacing=0.10,
    )
    fig_curv.add_trace(go.Scatter(
        x=s_arr, y=kappa1_arr, mode="lines",
        line=dict(color="red", width=2), name="κ₁",
    ), row=1, col=1)
    fig_curv.add_trace(go.Scatter(
        x=s_arr, y=kappa2_arr, mode="lines",
        line=dict(color="blue", width=2), name="κ₂",
    ), row=1, col=2)
    fig_curv.add_trace(go.Scatter(
        x=s_arr, y=omega_arr, mode="lines",
        line=dict(color="purple", width=2), name="ω",
    ), row=2, col=1)
    fig_curv.add_trace(go.Scatter(
        x=s_arr, y=kappa_mag, mode="lines",
        line=dict(color="#1f77b4", width=2), name="|κ|",
    ), row=2, col=2)

    for r in [1, 2]:
        for c in [1, 2]:
            fig_curv.update_xaxes(title_text="s [m]", row=r, col=c)

    fig_curv.update_yaxes(title_text="κ₁ [1/m]", row=1, col=1)
    fig_curv.update_yaxes(title_text="κ₂ [1/m]", row=1, col=2)
    fig_curv.update_yaxes(title_text="ω [rad/m]", row=2, col=1)
    fig_curv.update_yaxes(title_text="|κ| [1/m]", row=2, col=2)

    fig_curv.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig_curv, use_container_width=True)

    # ─── エネルギー ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 弾性エネルギー")
    st.latex(r"""
        E = \frac{1}{2}\int_0^L \left[
            A\,\kappa_1^2 + B\,\kappa_2^2 + C\,\omega^2
        \right] ds
    """)

    col_e1, col_e2, col_e3, col_e4 = st.columns(4)
    col_e1.metric("E_bend_1 (κ₁) [J]", f"{energy['E_bend_1']:.6f}")
    col_e2.metric("E_bend_2 (κ₂) [J]", f"{energy['E_bend_2']:.6f}")
    col_e3.metric("E_twist (ω) [J]", f"{energy['E_twist']:.6f}")
    col_e4.metric("E_total [J]", f"{energy['E_total']:.6f}")

    # エネルギー密度
    fig_density = go.Figure()
    fig_density.add_trace(go.Scatter(
        x=s_arr, y=energy["density_bend_1"], mode="lines",
        line=dict(color="red", width=2), name="e_bend_1 (κ₁)",
    ))
    fig_density.add_trace(go.Scatter(
        x=s_arr, y=energy["density_bend_2"], mode="lines",
        line=dict(color="blue", width=2), name="e_bend_2 (κ₂)",
    ))
    fig_density.add_trace(go.Scatter(
        x=s_arr, y=energy["density_twist"], mode="lines",
        line=dict(color="purple", width=2), name="e_twist (ω)",
    ))
    fig_density.update_layout(
        title="エネルギー密度  e(s) [J/m]",
        xaxis_title="s [m]", yaxis_title="e [J/m]",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_density, use_container_width=True)

    # ─── 内力・内部モーメント ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 内力・内部モーメント（材料座標系）")

    m_body_arr = result["m_body_arr"]
    n_body_arr = result["n_body_arr"]

    fig_internal = make_subplots(
        rows=1, cols=2,
        subplot_titles=("m_body(s) [N·m]", "n_body(s) [N]"),
        horizontal_spacing=0.10,
    )
    for j, (label, color) in enumerate(
        [("m₁", "red"), ("m₂", "blue"), ("m₃", "purple")]
    ):
        fig_internal.add_trace(go.Scatter(
            x=s_arr, y=m_body_arr[:, j], mode="lines",
            line=dict(color=color, width=2), name=label,
        ), row=1, col=1)
    for j, (label, color) in enumerate(
        [("n₁", "red"), ("n₂", "blue"), ("n₃", "purple")]
    ):
        fig_internal.add_trace(go.Scatter(
            x=s_arr, y=n_body_arr[:, j], mode="lines",
            line=dict(color=color, width=2, dash="dash"), name=label,
        ), row=1, col=2)

    fig_internal.update_xaxes(title_text="s [m]", row=1, col=1)
    fig_internal.update_xaxes(title_text="s [m]", row=1, col=2)
    fig_internal.update_yaxes(title_text="m [N·m]", row=1, col=1)
    fig_internal.update_yaxes(title_text="n [N]", row=1, col=2)
    fig_internal.update_layout(height=350)
    st.plotly_chart(fig_internal, use_container_width=True)

    # ─── フッター ────────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(
        "3D Elastica Tool  |  "
        "Kirchhoff rod: R'=R·Ω̂, r'=R·e₃, n'=-Ω×n, m'=-Ω×m-e₃×n  |  "
        "Ω=(m₁/A, m₂/B, m₃/C)  |  "
        "シューティング: m₀を求め、Ω(s)→R(s)→r(s) を復元"
    )
