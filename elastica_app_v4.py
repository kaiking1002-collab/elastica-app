"""
elastica_app_v4.py  --  DNA Elastica Modeling Tool v4.0

HOME画面 + 2D Elastica Tool + 3D DNA Rod Tool の3画面構成。

実行:
    streamlit run elastica_app_v4.py --server.port 8504
"""

import streamlit as st


st.set_page_config(
    page_title="DNA Elastica Modeling Tool",
    page_icon="🧬",
    layout="wide",
)


# ─── ツール選択（サイドバー最上部）────────────────────────────────────────────

page = st.sidebar.radio(
    "ツール選択",
    ["HOME", "2D Elastica Tool", "3D Elastica Tool"],
)


# ─── HOME ────────────────────────────────────────────────────────────────────

def render_home():
    st.title("🧬 DNA Elastica Modeling Tool")

    st.markdown(
        "このアプリは、**2次元Eulerエラスティカ**と、**3次元Kirchhoff rod / DNA rod モデル**を"
        "比較・可視化するための研究支援ツールです。"
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("2D Elastica Tool")
        st.write("平面Eulerエラスティカを解析・可視化します。")
        st.write("ψ(s), κ(s), x(s), y(s) を計算します。")
        st.markdown("")
        st.markdown("**機能:**")
        st.markdown(
            "- 片持ちはり型の平面エラスティカ\n"
            "- 楕円積分・ヤコビ楕円関数による解析解\n"
            "- モード分離（n=0..4）\n"
            "- 曲げエネルギー評価・モード間比較\n"
            "- 複数パラメータの形状比較\n"
            "- 動的シミュレーション"
        )
        st.markdown("")
        st.latex(r"EI\,\psi'' + P\sin(\psi + \alpha) = 0")

    with col2:
        st.subheader("3D Elastica Tool")
        st.write("Kirchhoff rod のつり合い方程式を直接解いて、空間エラスティカを求めます。")
        st.write("r(s), R(s), κ₁(s), κ₂(s), ω(s) を計算します。")
        st.markdown("")
        st.markdown("**機能:**")
        st.markdown(
            "- Kirchhoff rod ODE の数値積分\n"
            "- 初期モーメント m₀ のシューティング法\n"
            "- 3D中心線 r(s) と材料フレーム R(s) = [d₁, d₂, d₃]\n"
            "- 曲率 κ₁, κ₂ とねじれ ω の分布表示\n"
            "- 先端荷重 F と先端モーメント M の指定\n"
            "- 3D弾性エネルギー評価"
        )
        st.markdown("")
        st.latex(
            r"E = \frac{1}{2}\int_0^L \left["
            r"A\,\kappa_1^2 + B\,\kappa_2^2"
            r"+ C\,\omega^2 \right] ds"
        )

    st.markdown("---")

    st.markdown("### 設計コンセプト")
    st.markdown(
        "**2段構え:**\n\n"
        "1. **2D Tool:** 楕円積分パラメータ p を求め、ψ(s), κ(s) → x(s), y(s) を復元\n"
        "2. **3D Tool:** 初期モーメント m₀ を求め、Ω(s) = (κ₁, κ₂, ω) → R(s), r(s) を復元\n\n"
        "どちらも「未知パラメータをシューティングで決め、曲率を求め、積分で形状を復元する」"
        "という同じ構造を持っています。"
    )

    st.markdown("---")
    st.caption("← サイドバーからツールを選択してください。")


# ─── ページ分岐 ──────────────────────────────────────────────────────────────

if page == "HOME":
    render_home()
elif page == "2D Elastica Tool":
    from ui_2d import render_2d_elastica_tool
    render_2d_elastica_tool()
elif page == "3D Elastica Tool":
    from ui_3d import render_3d_dna_rod_tool
    render_3d_dna_rod_tool()
