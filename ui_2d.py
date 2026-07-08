"""
ui_2d.py  --  2D Euler Elastica の Streamlit UI

3タブ構成:
  - モード形状
  - 楕円関数
  - 複数形状比較
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy import special
from scipy.integrate import cumulative_trapezoid

from elastica2d import (
    compute_bending_energy,
    compute_elastica,
    compute_elastica_modes_by_P,
    compute_elliptic_integrals,
    compute_jacobi,
)


# ─── メイン UI レンダー ──────────────────────────────────────────────────────

COLORS_MODE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf", "#aec7e8",
]

PARAM_OPTIONS = {
    "α（荷重の向き）[deg]": [-90, -60, -45, -30, -15, 0, 15, 30, 45, 60, 90],
    "P（集中荷重）[N]": [0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
    "L（梁の長さ）[m]": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0],
    "EI（曲げ剛性）[N·m²]": [0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
}

PARAM_DEFAULTS = {
    "α（荷重の向き）[deg]": [-45, 0, 45],
    "P（集中荷重）[N]": [0.3, 0.5, 1.0, 2.0],
    "L（梁の長さ）[m]": [1.0, 2.0, 3.0, 5.0],
    "EI（曲げ剛性）[N·m²]": [0.5, 1.0, 2.0],
}


def render_2d_elastica_tool():
    """2D Elastica Tool のメイン描画関数。"""

    st.title("2D Euler Elastica Tool")
    st.caption(
        "v3.0: モード分離求解 `(2n+1)·K(p) − F_lower(p) = L√(P/EI)` (n=0..4)  |  "
        "角度回復: θ=2·arcsin(p·sn)（cos(θ/2)=dn>0 で主値）  |  p→1 安定: m1=1−p² + ellipkm1"
    )

    # ─── サイドバー ───────────────────────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.header("2D パラメータ")

    P = st.sidebar.number_input(
        "P（集中荷重）[N]", min_value=0.01, max_value=10000.0,
        value=0.5, step=0.1, format="%.3f",
        help="数値を直接入力できます（0.01〜10000）",
    )
    alpha_deg = st.sidebar.number_input(
        "α（荷重の向き）[deg]", min_value=-90, max_value=90,
        value=90, step=1,
        help="モデルの仮定上 −90〜90°（|sin(α/2)|≤p が必要）",
    )
    L = st.sidebar.number_input(
        "L（梁の長さ）[m]", min_value=0.01, max_value=100.0,
        value=3.0, step=0.1, format="%.3f",
        help="数値を直接入力できます（0.01〜100）",
    )
    EI = st.sidebar.number_input(
        "EI（曲げ剛性）[N·m²]", min_value=0.01, max_value=10000.0,
        value=1.0, step=0.1, format="%.3f",
        help="0 割り回避のため下限 0.01（0.01〜10000）",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**荷重の向き α（v3.0）**  \n"
        "Fx = −P·cos α,  Fy = P·sin α  \n"
        "90° = 下向き（鉛直）← デフォルト  \n"
        "0° = 左向き（軸圧縮）  \n"
        "−90° = 上向き（鉛直）  \n\n"
        "固定端 B: 原点, ψ(0)=0  \n"
        "自由端 C: 集中荷重 P  \n"
        "y 軸: 下向き正"
    )

    # ─── 全モード計算 ─────────────────────────────────────────────────────
    q_val = L * np.sqrt(max(P / EI, 0.0))
    all_modes = compute_elastica_modes_by_P(P, alpha_deg, L, EI, max_mode=4)

    result = compute_elastica(P, alpha_deg, L, EI)
    (s_arr, psi_arr, x_arr, y_arr, kappa_arr, p, m_val, psi0_val, found) = result

    alpha_rad = np.deg2rad(alpha_deg)
    m_arr, K_arr, E_arr = compute_elliptic_integrals()

    _m0 = all_modes[0]["m"] if all_modes[0]["found"] else m_val
    _p0 = all_modes[0]["p"] if all_modes[0]["found"] else p
    u_jac, sn_arr, cn_arr, dn_arr = compute_jacobi(_m0 if _m0 is not None else 0.5)

    P_cr = (np.pi ** 2 * EI) / (4.0 * L ** 2)

    # ─── モード存在状態 ──────────────────────────────────────────────────
    st.markdown("#### モード存在状態")

    _pc_cols = st.columns(3)
    _pc_cols[0].metric("P_cr = π²EI/(4L²) [N]", f"{P_cr:.4f}",
                       help="オイラー座屈荷重（片持ち梁: 固定端-自由端）")
    _pc_cols[1].metric("P / P_cr", f"{P / P_cr:.3f}",
                       help="1 を超えると座屈が発生する")
    _pc_cols[2].metric("q = L√(P/EI)", f"{q_val:.3f}",
                       help="各モードの臨界値 (α=90°): n=0: π/2≈1.57, n=1: 3π/2≈4.71, "
                            "n=2: 5π/2≈7.85, n=3: 7π/2≈11.0, n=4: 9π/2≈14.1")

    st.markdown("")

    _cols = st.columns(5)
    for _i, _r in enumerate(all_modes):
        if _r["found"]:
            _cols[_i].metric(
                f"モード {_r['mode']}",
                f"p = {_r['p']:.4f}",
                "✓ 存在",
            )
        else:
            _cols[_i].metric(
                f"モード {_r['mode']}",
                "─",
                "✗ 非存在",
                delta_color="off",
            )

    st.markdown("---")

    # ─── タブ ─────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(
        ["モード形状", "楕円関数", "複数形状比較"]
    )

    # ── タブ1: モード形状 ─────────────────────────────────────────────────
    with tab1:
        found_mode_nums = [r["mode"] for r in all_modes if r["found"]]

        if not found_mode_nums:
            st.warning("存在するモードがありません。P・L・EI を調整してください。")
        else:
            selected_modes = st.multiselect(
                "表示するモードを選択",
                options=list(range(5)),
                default=found_mode_nums,
                format_func=lambda n: (
                    f"モード {n}  ✓ (p={all_modes[n]['p']:.4f})"
                    if all_modes[n]["found"]
                    else f"モード {n}  ✗ 非存在"
                ),
            )

            show_results = [r for r in all_modes if r["mode"] in selected_modes and r["found"]]

            if not show_results:
                st.info("選択したモードに存在する解はありません。")
            else:
                fig_overlay = go.Figure()
                fig_overlay.add_shape(
                    type="line", x0=0, y0=0, x1=L, y1=0,
                    line=dict(color="lightgray", width=1.5, dash="dot"),
                )
                for _r in show_results:
                    _color = COLORS_MODE[_r["mode"]]
                    _y_disp = -_r["y_arr"]
                    fig_overlay.add_trace(go.Scatter(
                        x=_r["x_arr"], y=_y_disp, mode="lines",
                        line=dict(color=_color, width=2.5),
                        name=f"Mode {_r['mode']}  (p={_r['p']:.4f})",
                    ))
                    fig_overlay.add_trace(go.Scatter(
                        x=[_r["x_arr"][-1]], y=[_y_disp[-1]], mode="markers",
                        marker=dict(color=_color, size=10, symbol="square"),
                        showlegend=False,
                    ))
                fig_overlay.update_layout(
                    title=(f"Elastica — All Modes  |  "
                           f"P={P} N, α={alpha_deg}°, L={L} m, EI={EI} N·m²"),
                    xaxis_title="x [m]",
                    yaxis_title="y [m]",
                    yaxis=dict(scaleanchor="x", scaleratio=1),
                    height=450,
                    legend=dict(x=0.01, y=0.99),
                )
                st.plotly_chart(fig_overlay, use_container_width=True)

                _DASHES = ["solid", "dash", "dot", "dashdot", "longdash"]
                _WIDTHS = [2.5, 2.5, 2.5, 2.5, 2.5]
                _legend_cfg = dict(
                    orientation="h",
                    yanchor="bottom", y=1.02,
                    xanchor="left", x=0,
                )

                _col_psi, _col_kap = st.columns(2)

                with _col_psi:
                    fig_psi = go.Figure()
                    fig_psi.add_hline(y=0, line_dash="dot",
                                      line_color="lightgray", line_width=1)
                    for _r in show_results:
                        _n = _r["mode"]
                        fig_psi.add_trace(go.Scatter(
                            x=_r["s_arr"],
                            y=np.rad2deg(_r["psi_arr"]),
                            mode="lines",
                            line=dict(color=COLORS_MODE[_n],
                                      width=_WIDTHS[_n],
                                      dash=_DASHES[_n]),
                            name=f"Mode {_n}",
                        ))
                    fig_psi.update_layout(
                        title="接線角 ψ(s)",
                        xaxis_title="s [m]",
                        yaxis_title="ψ [deg]",
                        height=340,
                        legend=_legend_cfg,
                        margin=dict(t=70),
                    )
                    st.plotly_chart(fig_psi, use_container_width=True)

                with _col_kap:
                    fig_kap = go.Figure()
                    fig_kap.add_hline(y=0, line_dash="dot",
                                      line_color="lightgray", line_width=1)
                    for _r in show_results:
                        _n = _r["mode"]
                        fig_kap.add_trace(go.Scatter(
                            x=_r["s_arr"],
                            y=_r["kappa_arr"],
                            mode="lines",
                            line=dict(color=COLORS_MODE[_n],
                                      width=_WIDTHS[_n],
                                      dash=_DASHES[_n]),
                            name=f"Mode {_n}",
                        ))
                    fig_kap.update_layout(
                        title="曲率 κ(s)",
                        xaxis_title="s [m]",
                        yaxis_title="κ [1/m]",
                        height=340,
                        legend=_legend_cfg,
                        margin=dict(t=70),
                    )
                    st.plotly_chart(fig_kap, use_container_width=True)

                # 曲げエネルギー比較
                st.markdown("---")
                st.markdown("##### 曲げエネルギー比較（曲率コストのみ）")
                st.latex(r"E_{\mathrm{bend}} = \frac{EI}{2}\int_0^L \kappa(s)^2\,ds")
                st.caption(
                    "曲げエネルギー E_bend は、棒が曲がることによる内部エネルギーだけを表します。"
                    "外力がある場合、安定性やモード選択を考えるには、"
                    "外力仕事を含む全ポテンシャルエネルギー Π = E_bend − W_ext を見る必要があります。"
                )

                import pandas as pd

                _e_results = sorted(show_results, key=lambda r: r["mode"])
                _E0 = min(r["E_bend"] for r in _e_results)
                _min_bend_mode = min(_e_results, key=lambda r: r["E_bend"])["mode"]

                _c_bar, _c_cum = st.columns(2)

                with _c_bar:
                    fig_E = go.Figure()
                    fig_E.add_trace(go.Bar(
                        x=[f"Mode {r['mode']}" for r in _e_results],
                        y=[r["E_bend"] for r in _e_results],
                        marker_color=[COLORS_MODE[r["mode"]] for r in _e_results],
                        text=[f"{r['E_bend']:.3f}" for r in _e_results],
                        textposition="outside",
                    ))
                    fig_E.update_layout(
                        title=f"曲げエネルギー（★ 最小 = Mode {_min_bend_mode}）",
                        xaxis_title="モード", yaxis_title="E_bend [J]",
                        height=340, margin=dict(t=70),
                    )
                    st.plotly_chart(fig_E, use_container_width=True)

                with _c_cum:
                    fig_Ecum = go.Figure()
                    for _r in _e_results:
                        _n = _r["mode"]
                        fig_Ecum.add_trace(go.Scatter(
                            x=_r["s_arr"], y=_r["E_cum"], mode="lines",
                            line=dict(color=COLORS_MODE[_n],
                                      width=_WIDTHS[_n], dash=_DASHES[_n]),
                            name=f"Mode {_n}",
                        ))
                    fig_Ecum.update_layout(
                        title="弧長累積エネルギー E(s)＝(EI/2)∫₀ˢκ²dξ",
                        xaxis_title="s [m]", yaxis_title="E(s) [J]",
                        height=340, legend=_legend_cfg, margin=dict(t=70),
                    )
                    st.plotly_chart(fig_Ecum, use_container_width=True)

                # 全ポテンシャルエネルギー比較
                st.markdown("---")
                st.markdown("##### 全ポテンシャルエネルギー比較（外力仕事込み）")
                st.latex(r"""
                    \Pi_{\mathrm{rel}}
                    = E_{\mathrm{bend}} - W_{\mathrm{ext,rel}}, \qquad
                    W_{\mathrm{ext,rel}}
                    = F_x\,\Delta x_L + F_y\,\Delta y_L
                """)
                st.caption(
                    f"Fx = −P·cos α = {_e_results[0]['Fx']:.4f} N,  "
                    f"Fy = P·sin α = {_e_results[0]['Fy']:.4f} N  "
                    f"（P={P}, α={alpha_deg}°）  \n"
                    "Δx_L = x(L) − L,  Δy_L = y(L)（未変形直線 x=L, y=0 を基準）"
                )

                _min_pi_mode = min(_e_results, key=lambda r: r["Pi_rel"])["mode"]

                _c_pi_bar, _c_pi_table = st.columns(2)

                with _c_pi_bar:
                    _pi_vals = [r["Pi_rel"] for r in _e_results]
                    _pi_texts = []
                    for _r in _e_results:
                        _star = " ★" if _r["mode"] == _min_pi_mode else ""
                        _pi_texts.append(f"{_r['Pi_rel']:.3f}{_star}")
                    fig_Pi = go.Figure()
                    fig_Pi.add_trace(go.Bar(
                        x=[f"Mode {r['mode']}" for r in _e_results],
                        y=_pi_vals,
                        marker_color=[COLORS_MODE[r["mode"]] for r in _e_results],
                        text=_pi_texts,
                        textposition="outside",
                    ))
                    fig_Pi.update_layout(
                        title=f"全ポテンシャル Π_rel（★ 最小 = Mode {_min_pi_mode}）",
                        xaxis_title="モード", yaxis_title="Π_rel [J]",
                        height=340, margin=dict(t=70),
                    )
                    st.plotly_chart(fig_Pi, use_container_width=True)

                with _c_pi_table:
                    _pi_rows = [{
                        "Mode": f"Mode {_r['mode']}"
                                + ("  ★" if _r["mode"] == _min_pi_mode else ""),
                        "p": f"{_r['p']:.4f}",
                        "x(L)": f"{_r['xL']:.4f}",
                        "y(L)": f"{_r['yL']:.4f}",
                        "Δx(L)": f"{_r['dxL']:.4f}",
                        "Δy(L)": f"{_r['dyL']:.4f}",
                        "E_bend [J]": f"{_r['E_bend']:.5f}",
                        "W_ext_rel [J]": f"{_r['W_ext_rel']:.5f}",
                        "Π_rel [J]": f"{_r['Pi_rel']:.5f}",
                    } for _r in _e_results]
                    st.dataframe(
                        pd.DataFrame(_pi_rows),
                        use_container_width=True, hide_index=True,
                    )

                st.info(
                    f"★ 最小 = 計算された平衡枝の中で全ポテンシャルが最小（Mode {_min_pi_mode}）。  \n"
                    "曲げエネルギー最小のモードが、必ずしも外力下で安定なモードとは限りません。"
                    "外力がある場合は、外力仕事を含む全ポテンシャルエネルギー "
                    "Π = E_bend − W_ext を比較する必要があります。"
                    "ただし、厳密な安定性判定には各平衡解の二階変分解析が必要です。"
                )

                # 各モード詳細
                st.markdown("---")
                st.markdown("##### 各モードの詳細")

                for _r in show_results:
                    _delta = float(_r["y_arr"][-1])
                    _Delta = float(L - _r["x_arr"][-1])
                    _color = COLORS_MODE[_r["mode"]]

                    with st.expander(
                        f"モード {_r['mode']}  —  p={_r['p']:.4f},  "
                        f"κ₀={_r['kappa0']:.4f} 1/m,  ψ₀={np.rad2deg(_r['psi0_val']):.2f}°",
                        expanded=(len(show_results) == 1),
                    ):
                        _c_shape, _c_curves = st.columns(2)

                        with _c_shape:
                            _y_disp = -_r["y_arr"]
                            _fig_m = go.Figure()
                            _fig_m.add_shape(
                                type="line", x0=0, y0=0, x1=L, y1=0,
                                line=dict(color="lightgray", width=1.2, dash="dot"),
                            )
                            _fig_m.add_trace(go.Scatter(
                                x=_r["x_arr"], y=_y_disp, mode="lines",
                                line=dict(color=_color, width=3),
                                name=f"Mode {_r['mode']}",
                            ))
                            _fig_m.add_trace(go.Scatter(
                                x=[0], y=[0], mode="markers",
                                marker=dict(color="green", size=12, symbol="circle"),
                                name="固定端 B",
                            ))
                            _fig_m.add_trace(go.Scatter(
                                x=[_r["x_arr"][-1]], y=[_y_disp[-1]], mode="markers",
                                marker=dict(color="red", size=12, symbol="square"),
                                name="自由端 C",
                            ))
                            _arrow_len = max(L * 0.14, 0.3)
                            _fig_m.add_annotation(
                                x=_r["x_arr"][-1] - _arrow_len * np.cos(alpha_rad),
                                y=_y_disp[-1] - _arrow_len * np.sin(alpha_rad),
                                ax=_r["x_arr"][-1], ay=_y_disp[-1],
                                xref="x", yref="y", axref="x", ayref="y",
                                arrowhead=3, arrowwidth=2, arrowcolor="red",
                                text=f"P={P} (α={alpha_deg}°)",
                                font=dict(color="red", size=10),
                            )
                            _fig_m.update_layout(
                                title=f"Mode {_r['mode']}  Elastica",
                                xaxis_title="x [m]", yaxis_title="y [m]",
                                yaxis=dict(scaleanchor="x", scaleratio=1),
                                height=360, showlegend=True,
                                legend=dict(x=0.01, y=0.99),
                            )
                            st.plotly_chart(_fig_m, use_container_width=True)

                        with _c_curves:
                            _fig_tc = make_subplots(
                                rows=2, cols=1,
                                subplot_titles=("接線角 ψ(s) [deg]", "曲率 κ(s) [1/m]"),
                                vertical_spacing=0.28,
                            )
                            _fig_tc.add_trace(go.Scatter(
                                x=_r["s_arr"], y=np.rad2deg(_r["psi_arr"]), mode="lines",
                                line=dict(color="#ff7f0e", width=2), name="ψ [deg]",
                            ), row=1, col=1)
                            _fig_tc.add_trace(go.Scatter(
                                x=_r["s_arr"], y=_r["kappa_arr"], mode="lines",
                                line=dict(color="#2ca02c", width=2), name="κ [1/m]",
                            ), row=2, col=1)
                            _fig_tc.update_xaxes(title_text="s [m]", row=2, col=1)
                            _fig_tc.update_yaxes(title_text="ψ [deg]", row=1, col=1)
                            _fig_tc.update_yaxes(title_text="κ [1/m]", row=2, col=1)
                            _fig_tc.update_layout(height=360, showlegend=False)
                            st.plotly_chart(_fig_tc, use_container_width=True)

                        _fig_s = make_subplots(
                            rows=1, cols=3,
                            subplot_titles=("x(s) [m]", "y(s) [m]", "ψ(s) [deg]"),
                            horizontal_spacing=0.10,
                        )
                        _fig_s.add_trace(go.Scatter(
                            x=_r["s_arr"], y=_r["x_arr"], mode="lines",
                            line=dict(color="#1f77b4", width=2),
                        ), row=1, col=1)
                        _fig_s.add_trace(go.Scatter(
                            x=_r["s_arr"], y=_r["y_arr"], mode="lines",
                            line=dict(color="#ff7f0e", width=2),
                        ), row=1, col=2)
                        _fig_s.add_trace(go.Scatter(
                            x=_r["s_arr"], y=np.rad2deg(_r["psi_arr"]), mode="lines",
                            line=dict(color="#2ca02c", width=2),
                        ), row=1, col=3)
                        for _col_i, _ytitle in enumerate(["x [m]", "y [m]", "ψ [deg]"], 1):
                            _fig_s.update_xaxes(title_text="s [m]", row=1, col=_col_i)
                            _fig_s.update_yaxes(title_text=_ytitle, row=1, col=_col_i)
                        _fig_s.update_layout(height=280, showlegend=False)
                        st.plotly_chart(_fig_s, use_container_width=True)

                        st.info(
                            f"p = **{_r['p']:.5f}**,  m = p² = **{_r['m']:.5f}**  \n"
                            f"κ₀ = κ(0) = **{_r['kappa0']:.4f}** 1/m,  "
                            f"ψ₀ = ψ(L) = **{np.rad2deg(_r['psi0_val']):.3f}°**  \n"
                            f"E_bend = (EI/2)∫κ²ds = **{_r['E_bend']:.5f} J**  \n"
                            f"W_ext_rel = **{_r['W_ext_rel']:.5f} J**,  "
                            f"Π_rel = E_bend − W_ext_rel = **{_r['Pi_rel']:.5f} J**  \n"
                            f"自由端: x(L) = **{_r['x_arr'][-1]:.4f} m**,  "
                            f"δ = y(L) = **{_delta:.4f} m**,  "
                            f"Δ = L−x(L) = **{_Delta:.4f} m**"
                        )

    # ── タブ2: 楕円積分・ヤコビ楕円関数 ──────────────────────────────────
    with tab2:
        c_ell, c_jac = st.columns(2)

        with c_ell:
            fig_ell = go.Figure()
            fig_ell.add_trace(go.Scatter(
                x=m_arr, y=K_arr, mode="lines",
                line=dict(color="#1f77b4", width=2), name="K(m)",
            ))
            fig_ell.add_trace(go.Scatter(
                x=m_arr, y=E_arr, mode="lines",
                line=dict(color="#d62728", width=2), name="E(m)",
            ))
            for _r in all_modes:
                if _r["found"]:
                    fig_ell.add_vline(
                        x=_r["m"], line_dash="dash",
                        line_color=COLORS_MODE[_r["mode"]],
                        annotation_text=f"n={_r['mode']} m={_r['m']:.3f}",
                        annotation_position="top right",
                    )
            fig_ell.update_layout(
                title="完全楕円積分 K(m), E(m)",
                xaxis_title="m = p²", yaxis_title="値",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 6]),
                height=380,
            )
            st.plotly_chart(fig_ell, use_container_width=True)

        with c_jac:
            fig_jac = go.Figure()
            fig_jac.add_trace(go.Scatter(
                x=u_jac, y=sn_arr, mode="lines", line=dict(width=2), name="sn(u,p)",
            ))
            fig_jac.add_trace(go.Scatter(
                x=u_jac, y=cn_arr, mode="lines", line=dict(width=2), name="cn(u,p)",
            ))
            fig_jac.add_trace(go.Scatter(
                x=u_jac, y=dn_arr, mode="lines", line=dict(width=2), name="dn(u,p)",
            ))
            fig_jac.update_layout(
                title=f"ヤコビ楕円関数 (m={_m0:.3f}, p={_p0:.3f})" if _m0 else "ヤコビ楕円関数",
                xaxis_title="u", yaxis_title="値",
                height=380,
            )
            st.plotly_chart(fig_jac, use_container_width=True)

        st.markdown("---")
        st.markdown("##### 不完全楕円積分  F(φ, m)・E(φ, m)")

        _m_disp = _m0 if _m0 is not None else 0.5
        sin_phi1_cur = float(np.clip(
            1.0 / (np.sqrt(2.0) * max(_p0 if _p0 else 0.707, 1e-6)), -1.0, 1.0
        ))
        phi1_cur_deg = float(np.rad2deg(np.arcsin(sin_phi1_cur)))
        phi_plot = np.linspace(0.0, np.pi / 2, 400)
        phi_deg_plot = np.rad2deg(phi_plot)
        m_bg = [mv for mv in [0.0, 0.25, 0.5, 0.75, 0.9] if abs(mv - _m_disp) > 0.04]

        c_finc, c_einc = st.columns(2)

        with c_finc:
            fig_finc = go.Figure()
            for mv in m_bg:
                fig_finc.add_trace(go.Scatter(
                    x=phi_deg_plot, y=special.ellipkinc(phi_plot, mv),
                    mode="lines", name=f"m={mv:.2f}",
                    line=dict(width=1.2), opacity=0.45,
                ))
            fig_finc.add_trace(go.Scatter(
                x=phi_deg_plot, y=special.ellipkinc(phi_plot, _m_disp),
                mode="lines", name=f"m={_m_disp:.3f} (Mode 0)",
                line=dict(width=3, color="crimson"),
            ))
            fig_finc.add_vline(x=phi1_cur_deg, line_dash="dash", line_color="gray",
                               annotation_text=f"φ₁={phi1_cur_deg:.1f}°",
                               annotation_position="top left")
            fig_finc.add_trace(go.Scatter(
                x=[90], y=[float(special.ellipk(min(_m_disp, 0.9999)))],
                mode="markers", name="K(m)（φ=90°）",
                marker=dict(color="crimson", size=9, symbol="circle-open"),
            ))
            fig_finc.update_layout(
                title="不完全第一種楕円積分 F(φ, m)",
                xaxis_title="φ [deg]", yaxis_title="F(φ, m)",
                xaxis=dict(range=[0, 90]), height=370,
                legend=dict(x=0.01, y=0.99, font=dict(size=10)),
            )
            st.plotly_chart(fig_finc, use_container_width=True)

        with c_einc:
            fig_einc = go.Figure()
            for mv in m_bg:
                fig_einc.add_trace(go.Scatter(
                    x=phi_deg_plot, y=special.ellipeinc(phi_plot, mv),
                    mode="lines", name=f"m={mv:.2f}",
                    line=dict(width=1.2), opacity=0.45,
                ))
            fig_einc.add_trace(go.Scatter(
                x=phi_deg_plot, y=special.ellipeinc(phi_plot, _m_disp),
                mode="lines", name=f"m={_m_disp:.3f} (Mode 0)",
                line=dict(width=3, color="darkorange"),
            ))
            fig_einc.add_vline(x=phi1_cur_deg, line_dash="dash", line_color="gray",
                               annotation_text=f"φ₁={phi1_cur_deg:.1f}°",
                               annotation_position="top left")
            fig_einc.add_trace(go.Scatter(
                x=[90], y=[float(special.ellipe(min(_m_disp, 0.9999)))],
                mode="markers", name="E(m)（φ=90°）",
                marker=dict(color="darkorange", size=9, symbol="circle-open"),
            ))
            fig_einc.update_layout(
                title="不完全第二種楕円積分 E(φ, m)",
                xaxis_title="φ [deg]", yaxis_title="E(φ, m)",
                xaxis=dict(range=[0, 90]), height=370,
                legend=dict(x=0.01, y=0.99, font=dict(size=10)),
            )
            st.plotly_chart(fig_einc, use_container_width=True)

        st.info(
            f"**モード0: m = {_m_disp:.4f}（p = {_p0:.4f}）**  \n"
            if _p0 else "モード0解なし  \n"
        )

        st.markdown("**数式メモ — v3.0 モード分離求解**")
        st.latex(r"""
            (2n+1)\,K(p) - F\!\left(\phi_{\text{lower}},\, p^2\right)
            = L\sqrt{\frac{P}{EI}}  \qquad (n = 0, 1, 2, 3, 4)
        """)
        st.latex(r"""
            \phi_{\text{lower}} = \arcsin\!\left(\frac{\sin(\alpha/2)}{p}\right), \qquad
            m_1 = 1 - p^2 \text{ で安定化}
        """)
        st.markdown("**角度回復（arcsin 主値）**")
        st.latex(r"""
            \sin\tfrac{\theta}{2} = p\cdot\mathrm{sn}(u,m), \qquad
            \cos\tfrac{\theta}{2} = \mathrm{dn}(u,m) > 0
        """)
        st.latex(r"""
            \theta = 2\arcsin\!\left(p\cdot\mathrm{sn}(u,m)\right) \in (-\pi,\pi), \qquad
            \psi = \theta - \alpha
        """)
        st.caption(
            "inflectional elastica では 0<p<1 のとき cos(θ/2)=dn が全域で正なので "
            "θ/2 は (−π/2, π/2) に収まり、arcsin 主値で折り返しは起きません。"
        )

    # ── タブ3: 複数形状比較 ───────────────────────────────────────────────
    PARAM_CURRENT = {
        "α（荷重の向き）[deg]": alpha_deg,
        "P（集中荷重）[N]": P,
        "L（梁の長さ）[m]": L,
        "EI（曲げ剛性）[N·m²]": EI,
    }

    with tab3:
        st.markdown("##### 比較するパラメータを選んでください（モード 0 固定）")

        vary_param = st.radio(
            "変化させるパラメータ",
            options=list(PARAM_OPTIONS.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )

        options = list(PARAM_OPTIONS[vary_param])
        current = PARAM_CURRENT[vary_param]
        defaults = PARAM_DEFAULTS[vary_param]

        if current not in options:
            options = sorted(options + [current])

        options_set = set(options)
        valid_defaults = sorted(set(v for v in (defaults + [current]) if v in options_set))

        selected = st.multiselect(
            f"{vary_param} の値を選択（★ = サイドバーの現在値）",
            options=options,
            default=valid_defaults,
            format_func=lambda v: f"★ {v}" if v == current else str(v),
        )

        if not selected:
            st.warning("1つ以上の値を選択してください。")
        else:
            fixed_labels = {
                "α（荷重の向き）[deg]": f"P={P} N, L={L} m, EI={EI} N·m²",
                "P（集中荷重）[N]": f"α={alpha_deg}°, L={L} m, EI={EI} N·m²",
                "L（梁の長さ）[m]": f"α={alpha_deg}°, P={P} N, EI={EI} N·m²",
                "EI（曲げ剛性）[N·m²]": f"α={alpha_deg}°, P={P} N, L={L} m",
            }

            with st.spinner("計算中…"):
                curves = []
                for v in sorted(selected):
                    if vary_param == "α（荷重の向き）[deg]":
                        res = compute_elastica(P, v, L, EI)
                        label = f"α={v}°"
                    elif vary_param == "P（集中荷重）[N]":
                        res = compute_elastica(v, alpha_deg, L, EI)
                        label = f"P={v} N"
                    elif vary_param == "L（梁の長さ）[m]":
                        res = compute_elastica(P, alpha_deg, v, EI)
                        label = f"L={v} m"
                    else:
                        res = compute_elastica(P, alpha_deg, L, v)
                        label = f"EI={v} N·m²"
                    curves.append((res, label, v == current))

            fig_multi = go.Figure()
            for i, (res, label, is_cur) in enumerate(curves):
                xi = res[2]
                yi = -res[3]
                fig_multi.add_trace(go.Scatter(
                    x=xi, y=yi, mode="lines",
                    line=dict(
                        color=COLORS[i % len(COLORS)],
                        width=3.5 if is_cur else 1.8,
                        dash="solid" if is_cur else "dot",
                    ),
                    name=f"★ {label}" if is_cur else label,
                ))

            fig_multi.update_layout(
                title=(f"{vary_param} を変化  |  "
                       f"固定: {fixed_labels[vary_param]}  |  ★=現在値  |  Mode 0"),
                xaxis_title="x [m]", yaxis_title="y [m]",
                yaxis=dict(scaleanchor="x", scaleratio=1),
                height=520,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_multi, use_container_width=True)

            import pandas as pd
            st.markdown("**各曲線の自由端 C の座標**")
            rows = []
            for res, label, is_cur in curves:
                xi = res[2]
                yi_phys = res[3]
                psi0_i = np.rad2deg(res[7])
                conv = "✓" if res[8] else "✗"
                _L_cur = L if vary_param != "L（梁の長さ）[m]" else float(
                    label.split("=")[1].split(" ")[0])
                rows.append({
                    vary_param: f"{'★ ' if is_cur else ''}{label}",
                    "x(L) [m]": f"{xi[-1]:.4f}",
                    "δ=y(L) [m]": f"{yi_phys[-1]:.4f}",
                    "Δ=L−x(L) [m]": f"{_L_cur - xi[-1]:.4f}",
                    "ψ₀ [deg]": f"{psi0_i:.2f}",
                    "収束": conv,
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ─── フッター ────────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(
        "EI·ψ'' + P·sin(ψ+α) = 0  |  "
        "BC: ψ(0)=0（固定端）, ψ'(L)=0（自由端）  |  "
        "v3.0: モード分離 (2n+1)K(p)−F_lo=q, θ=2·arcsin(p·sn), m1=1−p² 安定化  |  "
        "座標: x 右向き正, y 下向き正  |  α: 90°=下向き, 0°=右向き"
    )
