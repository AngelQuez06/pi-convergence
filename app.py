"""Interactive Streamlit app comparing Xorshift64 Monte Carlo and Gauss-Legendre Pi approximations."""

import base64
import os
import time

import plotly.graph_objects as go
import streamlit as st

from kernels import (
    extract_mpf_details,
    format_magnitude,
    gauss_legendre,
    xorshift_montecarlo,
)


def load_base64_image(image_path: str) -> str:
    """Read an image file and return its Base64-encoded string, or empty if missing."""
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    return ""


def set_stage(next_stage: int) -> None:
    """Update the active UI stage in Streamlit session state."""
    st.session_state.stage = next_stage


st.set_page_config(page_title="La Salle π/5", layout="wide")

logo_b64 = load_base64_image(os.path.join("assets", "logo_salle.png"))
logo_html = (
    f'<img src="data:image/png;base64,{logo_b64}" '
    'style="position: fixed; top: 12px; right: 20px; width: clamp(120px, 14vw, 210px); '
    'z-index: 999999; pointer-events: none;">'
    if logo_b64
    else ""
)

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@700&family=Open+Sans:wght@400;600&display=swap');

#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
[data-testid="stHeader"] {{display: none;}}
[data-testid="stToolbar"] {{display: none;}}

@keyframes fadeIn {{
    0% {{ opacity: 0; transform: translateY(16px); }}
    100% {{ opacity: 1; transform: translateY(0); }}
}}

.fade-in-section {{
    animation: fadeIn 0.7s ease-out forwards;
}}

.title-lasalle {{
    font-family: 'Cinzel', serif;
    color: #003366;
    text-align: center;
    font-weight: 900;
    font-size: clamp(2.5rem, 6vw, 5.5rem);
    margin: 0;
}}

.motto-lasalle {{
    font-family: 'Cinzel', serif;
    color: #666666;
    text-align: center;
    font-style: italic;
    font-size: 0.9rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 6px;
}}

.body-text {{
    font-family: 'Open Sans', sans-serif;
}}

div.stButton > button:first-child {{
    background-color: #003366;
    color: white;
    border: none;
    transition: all 0.3s ease;
}}

div.stButton > button:first-child:hover {{
    background-color: #002244;
    transform: scale(1.02);
}}
</style>

{logo_html}

<div style="text-align: center; padding-top: 8px;">
    <h1 class="fade-in-section title-lasalle"><b>La Salle - π/5</b></h1>
    <p class="fade-in-section motto-lasalle">Indivisa Manent, lo unido permanece</p>
</div>
<hr class="fade-in-section">
""",
    unsafe_allow_html=True,
)

if "stage" not in st.session_state:
    st.session_state.stage = 1

if st.session_state.stage == 1:
    st.markdown("<div class='fade-in-section body-text'>", unsafe_allow_html=True)
    st.markdown("### Fundamentos del Proyecto")
    st.markdown(
        "Este sistema contrasta dos enfoques matemáticos radicalmente distintos para aproximar $\\pi$. "
        "El primer método, basado en **Monte Carlo**, utiliza un generador **Xorshift64** para estimar "
        "el área bajo una campana de Gauss comprimida en el intervalo $(0, 1]$."
    )
    st.markdown(
        "El segundo método implementa el algoritmo de **Gauss-Legendre**, fundamentado en la convergencia "
        "cuadrática de la media aritmético-geométrica con aritmética de precisión arbitraria (`mpmath`) "
        "más allá de los límites físicos de 64 bits."
    )
    st.markdown("<br>", unsafe_allow_html=True)
    _, col_center, _ = st.columns([1, 1, 1])
    with col_center:
        st.button(
            "CONFIGURAR PARÁMETROS",
            on_click=set_stage,
            args=(2,),
            use_container_width=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

elif st.session_state.stage == 2:
    st.markdown("<div class='fade-in-section body-text'>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.header("1. Método Aleatorio (Monte Carlo)")
        seed_input = st.number_input("Ingresa una Semilla:", min_value=1, value=24035241432, step=1)
        points_input = st.number_input(
            "Cantidad de iteraciones:", min_value=1000, value=500_000_000, step=10_000
        )
        st.info(f"Se procesarán {format_magnitude(points_input)} de operaciones estocásticas.")

    with col2:
        st.header("2. Método Analítico (Gauss-Legendre)")
        iterations_gl = st.number_input(
            "Iteraciones del algoritmo:", min_value=1, max_value=25, value=18, step=1
        )
        digits_gl = st.number_input(
            "Dígitos de precisión:",
            min_value=10,
            max_value=100_000,
            value=1000,
            step=10,
        )
        st.info(f"Se exigirán {format_magnitude(digits_gl)} de dígitos reales a la memoria.")

    st.markdown("<br>", unsafe_allow_html=True)
    col_left, _, col_right = st.columns([1, 1, 1])
    with col_left:
        st.button("VOLVER AL INICIO", on_click=set_stage, args=(1,), use_container_width=True)
    with col_right:
        if st.button("INICIAR SIMULACIÓN", use_container_width=True):
            st.session_state.seed = int(seed_input)
            st.session_state.points = int(points_input)
            st.session_state.iterations = int(iterations_gl)
            st.session_state.digits = int(digits_gl)
            set_stage(3)
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

elif st.session_state.stage == 3:
    st.markdown("<div class='fade-in-section body-text'>", unsafe_allow_html=True)

    with st.spinner(f"Procesando {format_magnitude(st.session_state.points)} evaluaciones..."):
        t0_mc = time.perf_counter()
        sample_step = max(1, st.session_state.points // 200_000)
        pi_mc, sample_x, sample_y = xorshift_montecarlo(
            st.session_state.seed, st.session_state.points, sample_step=sample_step
        )
        elapsed_mc = time.perf_counter() - t0_mc

        t0_gl = time.perf_counter()
        pi_gl = gauss_legendre(st.session_state.iterations, st.session_state.digits)
        details = extract_mpf_details(pi_gl, st.session_state.digits)
        elapsed_gl = time.perf_counter() - t0_gl

    st.success("Cálculos finalizados correctamente.")

    st.header("Resultados: Monte Carlo (Xorshift64)")
    col_mc1, col_mc2 = st.columns([1, 2])
    with col_mc1:
        st.metric(label="Valor aproximado", value=f"{pi_mc:.6f}")
        st.caption(f"Tiempo: {elapsed_mc:.3f} segundos")
        st.caption(f"Iteraciones procesadas: {format_magnitude(st.session_state.points)}")

    with col_mc2:
        fig = go.Figure(
            data=go.Scattergl(
                x=sample_x,
                y=sample_y,
                mode="markers",
                marker={"color": "#FF2B2B", "size": 2},
            )
        )
        fig.update_layout(
            title="Distribución del Algoritmo Aleatorio",
            xaxis_title="Cantidad",
            yaxis_title="Valor Aleatorio",
            height=450,
            margin={"l": 20, "r": 20, "t": 40, "b": 20},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.header("Resultados: Gauss-Legendre")

    col_gl1, col_gl2 = st.columns(2)
    with col_gl1:
        st.metric(
            label="Precisión configurada",
            value=f"{format_magnitude(st.session_state.digits)} dígitos",
        )
        st.caption(f"Tiempo: {elapsed_gl:.3f} segundos")
        st.caption(f"Error absoluto vs mp.pi: {details['abs_error_str']}")
    with col_gl2:
        st.write(f"- Bits de precisión en RAM: {format_magnitude(details['precision_bits'])}")
        st.write(f"- Bits activos en mantisa: {format_magnitude(details['active_bits'])}")
        st.write(f"- Tamaño del objeto: {details['memory_bytes']:,} bytes")

    with st.expander(f"Desplegar secuencia decimal ({format_magnitude(st.session_state.digits)} dígitos)"):
        st.download_button(
            label="Descargar decimales .txt",
            data=details["decimal_str"],
            file_name="pi_decimals.txt",
        )
        st.text_area(label="Vista previa:", value=details["decimal_str"], height=300)

    with st.expander(f"Desplegar cifra base binaria ({format_magnitude(details['active_bits'])} bits)"):
        st.download_button(
            label="Descargar binario .txt",
            data=details["binary_str"],
            file_name="pi_binary.txt",
        )
        st.text_area(label="Vista previa:", value=details["binary_str"], height=300)

    st.markdown("<br>", unsafe_allow_html=True)
    _, col_center, _ = st.columns([1, 1, 1])
    with col_center:
        st.button("REINICIAR SISTEMA", on_click=set_stage, args=(1,), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
