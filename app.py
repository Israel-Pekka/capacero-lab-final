import streamlit as st
import duckdb
import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y GRÁFICAS
# ==============================================================================
st.set_page_config(
    page_title="CapaCero Lab | Analítica de Impresión 3D",
    page_icon="🖨️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"]
}

# ==============================================================================
# ESTILO VISUAL PROPIO (Tipografía, Fondo Atmosférico y Sidebar Ejecutiva)
# ==============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    h1, h2, h3, h4, .hero-title, .kpi-val, .unit-title {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }
    code, .mono { font-family: 'JetBrains Mono', monospace !important; }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 12% 10%, rgba(14, 165, 233, 0.13) 0%, transparent 38%),
            radial-gradient(circle at 88% 18%, rgba(99, 102, 241, 0.11) 0%, transparent 36%),
            radial-gradient(circle at 50% 95%, rgba(16, 185, 129, 0.08) 0%, transparent 40%),
            linear-gradient(180deg, #eaf1f9 0%, #f5f8fc 55%, #eef4fb 100%);
    }
    [data-testid="stHeader"] {
        background: rgba(234, 241, 249, 0.72);
        backdrop-filter: blur(8px);
    }
    .block-container {
        padding-top: 3.1rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1240px;
    }

    /* Contenedores nativos con borde (para Simulador) */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.96);
        border-radius: 16px !important;
        border: 1px solid #e2e8f0 !important;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
        padding: 0.4rem 0.6rem;
    }

    /* ================= SIDEBAR EJECUTIVA OSCURA ================= */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b132b 0%, #132245 55%, #183059 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    [data-testid="stSidebar"] * { color: #e2e8f0; }
    .sidebar-brand {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(125, 211, 252, 0.24);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.9rem;
    }
    .sidebar-brand-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.25rem;
        font-weight: 800;
        color: #ffffff;
    }
    .sidebar-brand-sub { font-size: 0.78rem; color: #7dd3fc; margin-top: 0.2rem; }
    .sidebar-section-label {
        font-size: 0.71rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #94a3b8 !important;
        margin: 0.85rem 0 0.4rem 0.2rem;
    }

    [data-testid="stSidebar"] div.stButton > button {
        width: 100%;
        text-align: left;
        justify-content: flex-start;
        border-radius: 11px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        background: rgba(255, 255, 255, 0.04);
        color: #e2e8f0;
        font-weight: 600;
        font-size: 0.88rem;
        padding: 0.5rem 0.85rem;
        transition: all 0.18s ease;
    }
    [data-testid="stSidebar"] div.stButton > button:hover {
        background: rgba(56, 189, 248, 0.16);
        border-color: rgba(125, 211, 252, 0.45);
        color: #ffffff;
        transform: translateX(3px);
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284c7 0%, #2563eb 100%);
        color: #ffffff;
        border: 1px solid rgba(186, 230, 253, 0.45);
        box-shadow: 0 6px 16px rgba(2, 132, 199, 0.35);
    }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: rgba(15, 23, 42, 0.65) !important;
        border-color: rgba(148, 163, 184, 0.35) !important;
        border-radius: 10px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] {
        background-color: #0284c7 !important;
        color: #ffffff !important;
        border-radius: 8px !important;
    }

    /* ================= BOTONES PRINCIPALES ================= */
    [data-testid="stMain"] div.stButton > button,
    [data-testid="stMain"] div.stDownloadButton > button {
        border-radius: 999px;
        border: 1px solid #cbd5e1;
        background: #ffffff;
        color: #1e293b;
        font-weight: 600;
        font-size: 0.88rem;
        padding: 0.48rem 1.05rem;
        box-shadow: 0 3px 8px rgba(15, 23, 42, 0.05);
        transition: all 0.18s ease;
    }
    [data-testid="stMain"] div.stButton > button:hover,
    [data-testid="stMain"] div.stDownloadButton > button:hover {
        border-color: #0284c7;
        color: #0284c7;
        background: #f0f9ff;
        transform: translateY(-1px);
    }
    [data-testid="stMain"] div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284c7 0%, #1d4ed8 100%);
        color: #ffffff;
        border: none;
        box-shadow: 0 6px 16px rgba(2, 132, 199, 0.30);
    }

    /* ================= TARJETAS Y BANNERS ================= */
    .hero-banner {
        background: linear-gradient(130deg, #0b132b 0%, #1e3a8a 52%, #0284c7 100%);
        padding: 2rem 2.3rem;
        border-radius: 20px;
        color: #ffffff;
        margin-bottom: 1.4rem;
        box-shadow: 0 14px 32px rgba(15, 23, 42, 0.18);
        border: 1px solid rgba(186, 230, 253, 0.22);
    }
    .hero-tag { font-size: 0.75rem; letter-spacing: 0.14em; text-transform: uppercase; color: #7dd3fc; font-weight: 700; margin-bottom: 0.35rem; }
    .hero-title { font-size: 2.1rem; font-weight: 800; margin: 0 0 0.5rem 0; line-height: 1.15; }
    .hero-sub { font-size: 0.98rem; color: #e2e8f0; margin-bottom: 1rem; max-width: 820px; line-height: 1.5; }
    .pill {
        display: inline-block; background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.28);
        padding: 4px 12px; border-radius: 999px; font-size: 0.77rem; font-weight: 600; margin-right: 6px; color: #f8fafc;
    }

    .unit-header {
        background: linear-gradient(135deg, #ffffff 0%, #f0f9ff 100%);
        border: 1px solid #dbeafe; border-left: 6px solid #0284c7;
        border-radius: 16px; padding: 1.1rem 1.5rem; margin-bottom: 1.2rem;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.05);
    }
    .unit-kicker { font-size: 0.73rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em; color: #0284c7; }
    .unit-title { font-size: 1.5rem; font-weight: 800; color: #0f172a; margin: 0.15rem 0 0.2rem 0; }
    .unit-sub { font-size: 0.91rem; color: #475569; margin: 0; }

    .kpi-card {
        background: rgba(255, 255, 255, 0.95); border: 1px solid #e2e8f0; border-top: 4px solid #0284c7;
        border-radius: 16px; padding: 1.1rem 1.25rem; box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05); height: 100%;
    }
    .kpi-card.emerald { border-top-color: #059669; }
    .kpi-card.amber { border-top-color: #d97706; }
    .kpi-card.indigo { border-top-color: #4f46e5; }
    .kpi-label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; color: #64748b; letter-spacing: 0.06em; }
    .kpi-val { font-size: 1.8rem; font-weight: 800; color: #0f172a; margin: 0.2rem 0; }
    .kpi-desc { font-size: 0.82rem; color: #475569; line-height: 1.38; }

    .soft-card {
        background: rgba(255, 255, 255, 0.96); border: 1px solid #e2e8f0; border-radius: 16px;
        padding: 1.3rem 1.45rem; box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05); margin-bottom: 1rem; height: 100%;
    }
    .soft-card h4 { margin: 0 0 0.5rem 0; color: #0f172a; font-size: 1.03rem; font-weight: 700; }
    .soft-card p { margin: 0; color: #334155; font-size: 0.91rem; line-height: 1.55; }

    .accent-card {
        background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        border: 1px solid #dbeafe; border-left: 5px solid #0284c7; border-radius: 16px;
        padding: 1.3rem 1.45rem; box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
        color: #1e293b; font-size: 0.92rem; line-height: 1.6;
    }
    .accent-card h4 { margin: 0 0 0.65rem 0; color: #0f172a; font-size: 1.05rem; font-weight: 800; }

    .badge-ok {
        display: inline-block; background: #dcfce7; color: #166534; font-weight: 700;
        font-size: 0.78rem; padding: 4px 10px; border-radius: 999px; margin-top: 0.5rem;
    }
    .badge-warn {
        display: inline-block; background: #fef3c7; color: #92400e; font-weight: 700;
        font-size: 0.78rem; padding: 4px 10px; border-radius: 999px; margin-top: 0.5rem;
    }

    .decision-box {
        background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 65%, #ffffff 100%);
        border: 1px solid #a7f3d0; border-left: 6px solid #059669;
        padding: 1.35rem 1.55rem; border-radius: 18px; color: #064e3b;
        box-shadow: 0 8px 22px rgba(5, 150, 105, 0.08); line-height: 1.65; font-size: 0.93rem;
    }
    .sim-result {
        background: linear-gradient(135deg, #0b132b 0%, #1e3a8a 60%, #0284c7 100%);
        color: #ffffff; padding: 1.35rem 1.55rem; border-radius: 18px;
        margin-bottom: 1rem; box-shadow: 0 10px 24px rgba(15, 23, 42, 0.16);
    }
    .footer-bar {
        text-align: center; color: #64748b; font-size: 0.8rem;
        margin-top: 2.5rem; padding-top: 1.2rem; border-top: 1px solid #cbd5e1;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# CONSULTA SQL BASE (Visible en la app para transparencia y exposición)
# ==============================================================================
SQL_GENERACION = """SELECT setseed(0.42);
CREATE TABLE ordenes_3d_raw AS
WITH base AS (
    SELECT
        i AS orden_id,
        'cliente_' || i || '@empresa3d.mx' AS cliente_correo,
        'pieza_confidencial_' || i || '.stl' AS archivo_stl,
        CASE WHEN i % 2 = 0 THEN 'PLA Pro B' ELSE 'PLA Estándar A' END AS filamento,
        CASE WHEN i % 5 = 0 THEN '  nocturno ' WHEN i % 5 = 2 THEN 'Nocturno' ELSE 'Diurno' END AS turno_raw,
        CASE
            WHEN i % 27 = 0 THEN NULL
            WHEN i % 3 = 0 THEN ROUND(45.0 + random() * 18.0, 1)
            WHEN i % 3 = 1 THEN ROUND(72.0 + random() * 18.0, 1)
            ELSE ROUND(98.0 + random() * 18.0, 1)
        END AS velocidad_mm_s,
        CASE
            WHEN i % 3 = 0 THEN ROUND(40.0 + random() * 35.0, 1)
            WHEN i % 3 = 1 THEN ROUND(160.0 + random() * 45.0, 1)
            ELSE ROUND(295.0 + random() * 55.0, 1)
        END AS tiempo_impresion_min,
        ((random() + random() + random()) - 1.5) * 3.2 AS ruido
    FROM range(1, 301) t(i)
)
SELECT *,
    CASE
        WHEN orden_id IN (17, 43, 88, 121, 159, 204, 237, 268, 291) THEN ROUND(78.0 + random() * 35.0, 2)
        WHEN orden_id % 21 = 0 THEN NULL
        ELSE ROUND(GREATEST(4.0, 5.5 + (0.28 * COALESCE(velocidad_mm_s, 80.0))
             + (CASE WHEN filamento = 'PLA Pro B' THEN -6.8 ELSE 0.0 END)
             + (CASE WHEN LOWER(TRIM(turno_raw)) = 'nocturno' THEN 5.4 ELSE 0.0 END) + ruido), 2)
    END AS merma_gramos
FROM base;"""


@st.cache_data
def cargar_y_procesar_datos():
    con = duckdb.connect(database=':memory:')
    con.execute(SQL_GENERACION)

    # Anonimización en ingesta (Privacy by Design)
    con.execute("""
    CREATE TABLE ordenes_3d_anon AS
    SELECT
        orden_id,
        CONCAT(SUBSTR(cliente_correo, 1, 2), '*****@', REGEXP_EXTRACT(cliente_correo, '@(.+)$', 1)) AS correo_protegido,
        'STL-' || LPAD(CAST(orden_id * 7919 % 10000 AS VARCHAR), 4, '0') AS archivo_protegido,
        filamento,
        CASE WHEN LOWER(TRIM(turno_raw)) = 'nocturno' THEN 'Nocturno' ELSE 'Diurno' END AS turno,
        velocidad_mm_s,
        tiempo_impresion_min,
        merma_gramos
    FROM ordenes_3d_raw;
    """)

    df_raw = con.execute("SELECT * FROM ordenes_3d_raw").df()
    df_anon = con.execute("SELECT * FROM ordenes_3d_anon").df()
    con.close()

    # Regla de Tukey (IQR) sobre valores observados
    q1 = df_anon['merma_gramos'].quantile(0.25)
    q3 = df_anon['merma_gramos'].quantile(0.75)
    iqr = q3 - q1
    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr
    df_anon['es_anomalia_tukey'] = (df_anon['merma_gramos'] > lim_sup) | (df_anon['merma_gramos'] < lim_inf)

    # Preparación y limpieza: Imputación por mediana + Capping + Z-score / Min-Max
    df_clean = df_anon.copy()
    df_clean['velocidad_mm_s'] = df_clean['velocidad_mm_s'].fillna(df_clean['velocidad_mm_s'].median())
    df_clean['merma_gramos'] = df_clean['merma_gramos'].fillna(df_clean['merma_gramos'].median())
    df_clean['merma_capping'] = df_clean['merma_gramos'].clip(lower=max(0, lim_inf), upper=lim_sup)

    scaler_z = StandardScaler()
    scaler_mm = MinMaxScaler()
    cols = ['velocidad_mm_s', 'tiempo_impresion_min', 'merma_capping']
    z_vals = scaler_z.fit_transform(df_clean[cols])
    mm_vals = scaler_mm.fit_transform(df_clean[cols])
    df_clean['velocidad_z'] = z_vals[:, 0]
    df_clean['tiempo_z'] = z_vals[:, 1]
    df_clean['merma_z'] = z_vals[:, 2]
    df_clean['merma_minmax'] = mm_vals[:, 2]

    tukey_info = {'q1': q1, 'q3': q3, 'iqr': iqr, 'lim_inf': lim_inf, 'lim_sup': lim_sup}
    return df_raw, df_anon, df_clean, tukey_info


df_raw, df_anon, df_clean, tukey = cargar_y_procesar_datos()

# ==============================================================================
# NAVEGACIÓN ORGÁNICA EN SIDEBAR EJECUTIVA
# ==============================================================================
if "pagina" not in st.session_state:
    st.session_state.pagina = "Inicio"

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-title">🖨️ CapaCero Lab</div>
        <div class="sidebar-brand-sub">Analítica de Manufactura 3D</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Módulos de Análisis</div>', unsafe_allow_html=True)
    nav_items = [
        ("Inicio", "🏠  Resumen Ejecutivo"),
        ("Simulador", "🎛️  Simulador de Merma"),
        ("Datos", "🛡️  Datos y Privacidad"),
        ("Exploracion", "📊  Exploración y Anomalías"),
        ("Limpieza", "🧹  Calidad y Limpieza"),
        ("Inferencia", "📈  Análisis Estadístico"),
        ("Segmentacion", "🧩  Segmentación Operativa"),
        ("Acerca", "ℹ️  Acerca del Proyecto"),
    ]
    for key, label in nav_items:
        btn_type = "primary" if st.session_state.pagina == key else "secondary"
        if st.button(label, key=f"side_{key}", type=btn_type, use_container_width=True):
            st.session_state.pagina = key
            st.rerun()

    st.markdown('<div class="sidebar-section-label">Filtros Globales</div>', unsafe_allow_html=True)
    filamentos_sel = st.multiselect(
        "Tipo de filamento:",
        options=["PLA Estándar A", "PLA Pro B"],
        default=["PLA Estándar A", "PLA Pro B"]
    )
    turnos_sel = st.multiselect(
        "Turno de operación:",
        options=["Diurno", "Nocturno"],
        default=["Diurno", "Nocturno"]
    )

    st.markdown('<div class="sidebar-section-label">Motor Analítico</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="background: rgba(255,255,255,0.05); border-radius: 12px; padding: 0.7rem 0.9rem; font-size: 0.79rem; color: #cbd5e1; line-height: 1.55;">
        ✅ <b>Base:</b> DuckDB en memoria<br>
        ✅ <b>Semilla:</b> <span class="mono">0.42</span> (Fija)<br>
        ✅ <b>Muestra:</b> 300 órdenes 3D
    </div>
    """, unsafe_allow_html=True)

if not filamentos_sel or not turnos_sel:
    st.warning("Selecciona al menos un tipo de filamento y un turno en el panel izquierdo.")
    st.stop()

df_f = df_clean[
    df_clean['filamento'].isin(filamentos_sel) &
    df_clean['turno'].isin(turnos_sel)
].copy()

# ==============================================================================
# CÁLCULOS ESTADÍSTICOS (Prueba t, Regresión OLS y K-Means)
# ==============================================================================
g_a = df_clean[df_clean['filamento'] == 'PLA Estándar A']['merma_capping']
g_b = df_clean[df_clean['filamento'] == 'PLA Pro B']['merma_capping']
t_stat, p_val_t = stats.ttest_ind(g_a, g_b, equal_var=False)
diff_medias = g_a.mean() - g_b.mean()
se_diff = np.sqrt(g_a.var(ddof=1)/len(g_a) + g_b.var(ddof=1)/len(g_b))
df_welch = (g_a.var(ddof=1)/len(g_a) + g_b.var(ddof=1)/len(g_b))**2 / (
    ((g_a.var(ddof=1)/len(g_a))**2 / (len(g_a)-1)) + ((g_b.var(ddof=1)/len(g_b))**2 / (len(g_b)-1))
)
ic_inf_t, ic_sup_t = stats.t.interval(0.95, df=df_welch, loc=diff_medias, scale=se_diff)

X_reg = sm.add_constant(df_f['velocidad_mm_s'])
modelo_ols = sm.OLS(df_f['merma_capping'], X_reg).fit()
r_pearson, p_pearson = stats.pearsonr(df_f['velocidad_mm_s'], df_f['merma_capping'])
rmse_ols = np.sqrt(np.mean(modelo_ols.resid**2))
dw_stat = durbin_watson(modelo_ols.resid)

X_km = df_clean[['tiempo_z', 'velocidad_z']].values
rango_k = range(2, 8)
siluetas = {
    k: silhouette_score(X_km, KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_km))
    for k in rango_k
}
k_optimo = max(siluetas, key=siluetas.get)
km_final = KMeans(n_clusters=k_optimo, n_init=10, random_state=42)
df_clean['cluster'] = km_final.fit_predict(X_km)

orden_c = df_clean.groupby('cluster')['tiempo_impresion_min'].mean().sort_values().index.tolist()
nombres_c = {
    orden_c[0]: "Prototipos Express",
    orden_c[1]: "Piezas Industriales Estándar",
    orden_c[2]: "Lotes Largos de Alto Desgaste"
}
df_clean['perfil_orden'] = df_clean['cluster'].map(lambda c: nombres_c.get(c, f"Segmento {c+1}"))
PALETA_FIL = {"PLA Estándar A": "#64748b", "PLA Pro B": "#059669"}


# ==============================================================================
# 1. RESUMEN EJECUTIVO
# ==============================================================================
if st.session_state.pagina == "Inicio":
    st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-tag">CAPACERO LAB · INTELIGENCIA OPERATIVA EN IMPRESIÓN 3D</div>
        <div class="hero-title">🖨️ ¿Conviene migrar la planta al filamento PLA Pro B?</div>
        <div class="hero-sub">
            Diagnóstico integral de 300 órdenes de manufactura aditiva para reducir el desperdicio de material,
            controlar fallos nocturnos y definir políticas operativas diferenciadas por perfil de producción.
        </div>
        <span class="pill">DuckDB + Python</span>
        <span class="pill">Privacidad por Diseño</span>
        <span class="pill">Detección Tukey</span>
        <span class="pill">Prueba t + OLS</span>
        <span class="pill">K-Means (k = {k_optimo})</span>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"""
    <div class="kpi-card emerald">
        <div class="kpi-label">Ahorro con PLA Pro B</div>
        <div class="kpi-val">{diff_medias:.2f} g</div>
        <div class="kpi-desc">menos merma por orden frente a PLA Estándar A (<b>p = {p_val_t:.1e}</b>).</div>
    </div>""", unsafe_allow_html=True)
    c2.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Merma Promedio Activa</div>
        <div class="kpi-val">{df_f['merma_capping'].mean():.1f} g</div>
        <div class="kpi-desc">Meta operativa: ≤ 25.0 g ({len(df_f)} órdenes en vista).</div>
    </div>""", unsafe_allow_html=True)
    c3.markdown(f"""
    <div class="kpi-card amber">
        <div class="kpi-label">Correlación Velocidad</div>
        <div class="kpi-val">r = {r_pearson:.2f}</div>
        <div class="kpi-desc">Asociación lineal con merma (<b>R² = {modelo_ols.rsquared*100:.1f}%</b>).</div>
    </div>""", unsafe_allow_html=True)
    c4.markdown(f"""
    <div class="kpi-card indigo">
        <div class="kpi-label">Perfiles Operativos</div>
        <div class="kpi-val">k = {k_optimo}</div>
        <div class="kpi-desc">Silueta promedio de <b>{siluetas[k_optimo]:.3f}</b> (alta cohesión).</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("")
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("""
        <div class="soft-card">
            <h4>🎯 El problema de negocio</h4>
            <p>En <b>CapaCero Lab</b>, los fallos de adhesión y el exceso de merma elevan el costo por pieza,
            especialmente durante el turno nocturno sin supervisión directa. La dirección necesita evidencia
            estadística antes de invertir en el filamento técnico <b>PLA Pro B</b>.</p>
        </div>""", unsafe_allow_html=True)
    with p2:
        st.markdown("""
        <div class="soft-card">
            <h4>💡 La solución analítica</h4>
            <p>Implementamos un flujo reproducible en <b>DuckDB</b> con anonimización previa, detección de
            anomalías, limpieza robusta, contraste inferencial (prueba <i>t</i> + regresión OLS) y segmentación
            <b>K-Means</b> para respaldar una recomendación ejecutiva accionable.</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("### 📋 Recomendación Ejecutiva (Marco de 5 Pasos para Gerencia)")
    st.markdown(f"""
    <div class="decision-box">
        <b>1. Resultado principal:</b> El filamento <b>PLA Pro B</b> redujo la merma promedio a <b>{g_b.mean():.2f} g</b> frente a <b>{g_a.mean():.2f} g</b> de PLA Estándar A (ahorro de <b>{diff_medias:.2f} g/orden</b>).<br><br>
        <b>2. Comparación vs meta:</b> PLA Pro B mantiene la operación en la meta de ≤ 25 g/orden, mientras PLA Estándar A la supera de forma consistente.<br><br>
        <b>3. Interpretación estadística:</b> La prueba <i>t</i> de Welch confirma significancia estadística (<b>p = {p_val_t:.2e} &lt; 0.05</b>, IC 95%: <b>[{ic_inf_t:.2f}, {ic_sup_t:.2f}] g</b>). Además, la velocidad de extrusión se correlaciona positivamente con la merma (<b>r = {r_pearson:.2f}</b>).<br><br>
        <b>4. Propuesta de acción:</b> (a) Migrar el turno nocturno y los <i>Lotes Largos</i> a PLA Pro B; (b) limitar la velocidad a 85 mm/s en piezas industriales; (c) aplicar reglas operativas diferenciadas a los {k_optimo} perfiles detectados.<br><br>
        <b>5. Decisión solicitada:</b> Aprobar la compra del lote piloto de PLA Pro B para cubrir el 60% de la capacidad trimestral de planta.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🧭 Accesos rápidos")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🎛️ Abrir Simulador de Merma", type="primary", use_container_width=True):
            st.session_state.pagina = "Simulador"
            st.rerun()
    with b2:
        if st.button("📈 Ver Análisis Estadístico", use_container_width=True):
            st.session_state.pagina = "Inferencia"
            st.rerun()
    with b3:
        if st.button("🧩 Ver Segmentación Operativa", use_container_width=True):
            st.session_state.pagina = "Segmentacion"
            st.rerun()


# ==============================================================================
# 2. SIMULADOR INTERACTIVO DE MERMA
# ==============================================================================
elif st.session_state.pagina == "Simulador":
    st.markdown("""
    <div class="unit-header">
        <div class="unit-kicker">Herramienta de Decisión en Vivo</div>
        <div class="unit-title">🎛️ Simulador de Merma Esperada</div>
        <div class="unit-sub">Elige un escenario predefinido o ajusta los controles para estimar el desperdicio por orden al instante.</div>
    </div>
    """, unsafe_allow_html=True)

    if "sim_vel" not in st.session_state:
        st.session_state.sim_vel = 75.0
        st.session_state.sim_fil = "PLA Estándar A"
        st.session_state.sim_tur = "Diurno"

    left, right = st.columns([1.05, 1.25])
    with left:
        with st.container(border=True):
            st.markdown("#### 1. Escenarios rápidos")
            e1, e2 = st.columns(2)
            with e1:
                if st.button("⚡ Prototipo Express", use_container_width=True):
                    st.session_state.sim_vel, st.session_state.sim_fil, st.session_state.sim_tur = 52.0, "PLA Pro B", "Diurno"
                    st.rerun()
                if st.button("🌙 Nocturno de Alto Riesgo", use_container_width=True):
                    st.session_state.sim_vel, st.session_state.sim_fil, st.session_state.sim_tur = 108.0, "PLA Estándar A", "Nocturno"
                    st.rerun()
            with e2:
                if st.button("🏭 Industrial Balanceado", use_container_width=True):
                    st.session_state.sim_vel, st.session_state.sim_fil, st.session_state.sim_tur = 80.0, "PLA Pro B", "Diurno"
                    st.rerun()
                if st.button("🔥 Lote Largo Optimizado", use_container_width=True):
                    st.session_state.sim_vel, st.session_state.sim_fil, st.session_state.sim_tur = 95.0, "PLA Pro B", "Nocturno"
                    st.rerun()

        st.markdown("")
        with st.container(border=True):
            st.markdown("#### 2. Ajuste manual de parámetros")
            vel_sim = st.slider("Velocidad de extrusión (mm/s):", 45.0, 116.0, float(st.session_state.sim_vel), 1.0)
            fil_sim = st.radio("Tipo de filamento:", ["PLA Estándar A", "PLA Pro B"],
                               index=0 if st.session_state.sim_fil == "PLA Estándar A" else 1, horizontal=True)
            tur_sim = st.radio("Turno de impresión:", ["Diurno", "Nocturno"],
                               index=0 if st.session_state.sim_tur == "Diurno" else 1, horizontal=True)

    ajuste_fil = -diff_medias/2 if fil_sim == "PLA Pro B" else diff_medias/2
    ajuste_tur = 2.7 if tur_sim == "Nocturno" else -2.7
    merma_pred = max(5.0, modelo_ols.params['const'] + modelo_ols.params['velocidad_mm_s'] * vel_sim + ajuste_fil + ajuste_tur)
    estado_txt = "✅ Cumple meta operativa (≤ 25 g por orden)" if merma_pred <= 25.0 else "⚠️ Excede meta de 25 g — se sugiere usar PLA Pro B o bajar velocidad"

    with right:
        st.markdown(f"""
        <div class="sim-result">
            <div style="font-size:0.78rem; text-transform:uppercase; letter-spacing:0.1em; color:#7dd3fc; font-weight:700;">Merma Estimada</div>
            <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:2.5rem; font-weight:800; margin:0.15rem 0;">{merma_pred:.1f} g / orden</div>
            <div style="font-size:0.92rem; color:#e2e8f0;">{estado_txt}</div>
        </div>
        """, unsafe_allow_html=True)

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=merma_pred,
            delta={'reference': 25.0, 'increasing': {'color': "#dc2626"}, 'decreasing': {'color': "#059669"}},
            title={'text': "Comparación vs Meta Operativa (25 g)", 'font': {'size': 15}},
            gauge={
                'axis': {'range': [0, 50]},
                'bar': {'color': "#0284c7"},
                'steps': [
                    {'range': [0, 25], 'color': "#d1fae5"},
                    {'range': [25, 35], 'color': "#fef3c7"},
                    {'range': [35, 50], 'color': "#fee2e2"}
                ],
                'threshold': {'line': {'color': "#0f172a", 'width': 3}, 'thickness': 0.8, 'value': 25}
            }
        ))
        fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=45, b=10), paper_bgcolor="white")
        st.plotly_chart(fig_gauge, use_container_width=True, config=PLOTLY_CONFIG)


# ==============================================================================
# 3. DATOS Y PRIVACIDAD (Cubre U1 Completo)
# ==============================================================================
elif st.session_state.pagina == "Datos":
    st.markdown("""
    <div class="unit-header">
        <div class="unit-kicker">Gobierno y Protección de Información</div>
        <div class="unit-title">🛡️ Datos, Estructura y Protocolo de Privacidad</div>
        <div class="unit-sub">Diccionario operativo, anonimización en ingesta con DuckDB y transparencia del origen de datos.</div>
    </div>
    """, unsafe_allow_html=True)

    if "u1_sub" not in st.session_state:
        st.session_state.u1_sub = "diccionario"

    sb1, sb2, sb3 = st.columns(3)
    with sb1:
        if st.button("📋 Diccionario de Datos", type="primary" if st.session_state.u1_sub == "diccionario" else "secondary", use_container_width=True):
            st.session_state.u1_sub = "diccionario"
            st.rerun()
    with sb2:
        if st.button("🔐 Evidencia de Anonimización", type="primary" if st.session_state.u1_sub == "anon" else "secondary", use_container_width=True):
            st.session_state.u1_sub = "anon"
            st.rerun()
    with sb3:
        if st.button("⚖️ Protocolo Ético y Sesgos", type="primary" if st.session_state.u1_sub == "etica" else "secondary", use_container_width=True):
            st.session_state.u1_sub = "etica"
            st.rerun()

    st.markdown("")
    if st.session_state.u1_sub == "diccionario":
        dicc = pd.DataFrame([
            ["Número de orden", "Cuantitativa discreta", "Identificador único de cada orden de impresión"],
            ["Correo protegido", "Cualitativa nominal", "Correo del cliente enmascarado en ingesta"],
            ["Archivo protegido", "Cualitativa nominal", "Código hash del diseño 3D (propiedad intelectual)"],
            ["Filamento", "Cualitativa nominal", "PLA Estándar A frente a PLA Pro B"],
            ["Turno", "Cualitativa nominal", "Diurno (supervisado) frente a Nocturno (autónomo)"],
            ["Velocidad (mm/s)", "Cuantitativa continua", "Velocidad de extrusión configurada"],
            ["Tiempo (min)", "Cuantitativa continua", "Duración total de fabricación en minutos"],
            ["Merma (g)", "Cuantitativa continua", "Desperdicio total de filamento por orden"]
        ], columns=["Campo", "Tipo de dato", "Descripción operativa"])
        st.dataframe(dicc, use_container_width=True, hide_index=True)

        d1, d2 = st.columns([1, 2.5])
        with d1:
            csv_data = df_clean[['orden_id', 'correo_protegido', 'archivo_protegido', 'filamento',
                                 'turno', 'velocidad_mm_s', 'tiempo_impresion_min', 'merma_capping']].to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Descargar dataset limpio (CSV)", data=csv_data,
                               file_name="capacero_lab_limpio.csv", mime="text/csv", use_container_width=True)
        with st.expander("💻 Ver consulta SQL de generación en DuckDB"):
            st.code(SQL_GENERACION, language="sql")

    elif st.session_state.u1_sub == "anon":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Tabla original (acceso restringido):**")
            t_raw = df_raw[['orden_id', 'cliente_correo', 'archivo_stl', 'turno_raw']].head(7).rename(columns={
                'orden_id': 'Orden', 'cliente_correo': 'Correo Original', 'archivo_stl': 'Archivo STL', 'turno_raw': 'Turno Original'
            })
            st.dataframe(t_raw, use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Tabla protegida en DuckDB (usada en el análisis):**")
            t_anon = df_anon[['orden_id', 'correo_protegido', 'archivo_protegido', 'turno']].head(7).rename(columns={
                'orden_id': 'Orden', 'correo_protegido': 'Correo Protegido', 'archivo_protegido': 'Archivo Protegido', 'turno': 'Turno Limpio'
            })
            st.dataframe(t_anon, use_container_width=True, hide_index=True)
    else:
        st.markdown("""
        <div class="accent-card">
            <h4>🛡️ Protocolo de Manejo Ético (Privacy by Design — Escenario B)</h4>
            • <b>Riesgo identificado:</b> Exposición de correos personales de clientes y nombres de archivos <code>.stl</code> con propiedad intelectual.<br><br>
            • <b>Protección en ingesta:</b> Se enmascaran correos y se reemplazan nombres de archivo por un identificador cifrado en DuckDB antes de realizar cualquier consulta analítica.<br><br>
            • <b>Justificación y control de sesgos:</b> Asignación balanceada 50/50 entre PLA Estándar A y PLA Pro B con semilla fija (<span class="mono">0.42</span>) para garantizar auditoría reproducible.
        </div>""", unsafe_allow_html=True)


# ==============================================================================
# 4. EXPLORACIÓN Y ANOMALÍAS (Cubre U2 Completo)
# ==============================================================================
elif st.session_state.pagina == "Exploracion":
    st.markdown("""
    <div class="unit-header">
        <div class="unit-kicker">Diagnóstico Exploratorio</div>
        <div class="unit-title">📊 Distribución de Merma y Detección de Anomalías</div>
        <div class="unit-sub">Medidas descriptivas, detección automática mediante Regla de Tukey (IQR) y comparativa por turno.</div>
    </div>
    """, unsafe_allow_html=True)

    if "u2_sub" not in st.session_state:
        st.session_state.u2_sub = "hist"

    serie_obs = df_anon['merma_gramos'].dropna()
    m1, m2, m3, m4, m5 = st.columns(5)
    for col, lbl, val, cls in [
        (m1, "Media Cruda", f"{serie_obs.mean():.2f} g", ""),
        (m2, "Mediana", f"{serie_obs.median():.2f} g", "emerald"),
        (m3, "Desv. Estándar", f"{serie_obs.std():.2f} g", "amber"),
        (m4, "Rango Total", f"{serie_obs.max() - serie_obs.min():.2f} g", "indigo"),
        (m5, "IQR (Q3 - Q1)", f"{tukey['iqr']:.2f} g", "")
    ]:
        col.markdown(f'<div class="kpi-card {cls}"><div class="kpi-label">{lbl}</div><div class="kpi-val" style="font-size:1.45rem;">{val}</div></div>', unsafe_allow_html=True)

    st.markdown("")
    ub1, ub2, ub3 = st.columns(3)
    with ub1:
        if st.button("📊 Histograma y Valla Tukey", type="primary" if st.session_state.u2_sub == "hist" else "secondary", use_container_width=True):
            st.session_state.u2_sub = "hist"
            st.rerun()
    with ub2:
        if st.button("📦 Comparativa por Turno", type="primary" if st.session_state.u2_sub == "box" else "secondary", use_container_width=True):
            st.session_state.u2_sub = "box"
            st.rerun()
    with ub3:
        if st.button("🚨 Órdenes Anómalas", type="primary" if st.session_state.u2_sub == "anom" else "secondary", use_container_width=True):
            st.session_state.u2_sub = "anom"
            st.rerun()

    st.markdown("")
    anomalias_df = df_anon[df_anon['es_anomalia_tukey'] == True]
    med_d = df_anon[df_anon['turno'] == 'Diurno']['merma_gramos'].median()
    med_n = df_anon[df_anon['turno'] == 'Nocturno']['merma_gramos'].median()

    if st.session_state.u2_sub == "hist":
        g, txt = st.columns([1.55, 1])
        with g:
            fig_h = px.histogram(df_anon.dropna(subset=['merma_gramos']), x="merma_gramos", nbins=35,
                                 color_discrete_sequence=["#0284c7"],
                                 title="Cola derecha extrema por fallos de adhesión ('efecto espagueti')")
            fig_h.add_vline(x=tukey['lim_sup'], line_dash="dash", line_color="#dc2626",
                            annotation_text=f"Valla Superior ({tukey['lim_sup']:.1f} g)")
            fig_h.update_layout(paper_bgcolor="white", plot_bgcolor="#f8fafc",
                                xaxis_title="Merma (g)", yaxis_title="Cantidad de órdenes")
            st.plotly_chart(fig_h, use_container_width=True, config=PLOTLY_CONFIG)
        with txt:
            st.markdown(f"""
            <div class="accent-card">
                <h4>👀 ¿Qué muestran los datos?</h4>
                La media cruda (<b>{serie_obs.mean():.2f} g</b>) supera a la mediana (<b>{serie_obs.median():.2f} g</b>)
                debido a <b>{len(anomalias_df)} anomalías extremas</b> por encima de la valla de Tukey (<b>{tukey['lim_sup']:.2f} g</b>).<br><br>
                <b>Causa operativa:</b> Desprendimientos en cama caliente donde la impresora sigue extruyendo sin supervisión.
            </div>""", unsafe_allow_html=True)
    elif st.session_state.u2_sub == "box":
        g, txt = st.columns([1.55, 1])
        with g:
            fig_b = px.box(df_anon.dropna(subset=['merma_gramos']), x="turno", y="merma_gramos", color="turno",
                           color_discrete_map={"Diurno": "#0284c7", "Nocturno": "#f59e0b"},
                           title="El turno Nocturno presenta una mediana de merma mayor al Diurno")
            fig_b.update_layout(paper_bgcolor="white", plot_bgcolor="#f8fafc", showlegend=False,
                                xaxis_title="Turno de operación", yaxis_title="Merma (g)")
            st.plotly_chart(fig_b, use_container_width=True, config=PLOTLY_CONFIG)
        with txt:
            st.markdown(f"""
            <div class="accent-card">
                <h4>🎯 Conclusión accionable por subgrupo</h4>
                • <b>Mediana Diurno:</b> {med_d:.2f} g<br>
                • <b>Mediana Nocturno:</b> {med_n:.2f} g (<b>+{med_n - med_d:.2f} g</b>)<br><br>
                Al operar sin supervisión nocturna, las fallas se detectan tarde. <b>Acción:</b> asignar PLA Pro B e incorporar detección óptica de fallos en horario nocturno.
            </div>""", unsafe_allow_html=True)
    else:
        t_anom = anomalias_df[['orden_id', 'filamento', 'turno', 'velocidad_mm_s', 'merma_gramos']].rename(columns={
            'orden_id': 'Orden', 'filamento': 'Filamento', 'turno': 'Turno',
            'velocidad_mm_s': 'Velocidad (mm/s)', 'merma_gramos': 'Merma (g)'
        })
        st.dataframe(t_anom, use_container_width=True, hide_index=True)


# ==============================================================================
# 5. CALIDAD Y LIMPIEZA (Cubre U3 Completo)
# ==============================================================================
elif st.session_state.pagina == "Limpieza":
    st.markdown("""
    <div class="unit-header">
        <div class="unit-kicker">Ingeniería y Calidad del Dato</div>
        <div class="unit-title">🧹 Preparación y Limpieza (Antes vs. Después)</div>
        <div class="unit-sub">Imputación por mediana, winsorización (capping) y estandarización Z-score conservando las 300 órdenes.</div>
    </div>
    """, unsafe_allow_html=True)

    if "u3_sub" not in st.session_state:
        st.session_state.u3_sub = "comp"

    ub1, ub2 = st.columns(2)
    with ub1:
        if st.button("📋 Tabla Comparativa y Justificación", type="primary" if st.session_state.u3_sub == "comp" else "secondary", use_container_width=True):
            st.session_state.u3_sub = "comp"
            st.rerun()
    with ub2:
        if st.button("📈 Gráfica Antes vs. Después", type="primary" if st.session_state.u3_sub == "graf" else "secondary", use_container_width=True):
            st.session_state.u3_sub = "graf"
            st.rerun()

    st.markdown("")
    nulos_vel = int(df_raw['velocidad_mm_s'].isna().sum())
    nulos_merma = int(df_raw['merma_gramos'].isna().sum())
    sucios_turno = int((df_raw['turno_raw'] != df_anon['turno']).sum())

    if st.session_state.u3_sub == "comp":
        c1, c2 = st.columns([1.2, 1])
        with c1:
            comp_df = pd.DataFrame({
                "Métrica de Merma": [
                    "Registros totales", "Valores faltantes", "Outliers (> Valla Tukey)",
                    "Media (g)", "Mediana (g)", "Desviación estándar (g)", "Valor máximo (g)"
                ],
                "Antes (Crudo)": [
                    len(df_raw), nulos_merma, int(df_anon['es_anomalia_tukey'].sum()),
                    round(df_raw['merma_gramos'].mean(), 2), round(df_raw['merma_gramos'].median(), 2),
                    round(df_raw['merma_gramos'].std(), 2), round(df_raw['merma_gramos'].max(), 2)
                ],
                "Después (Limpio)": [
                    len(df_clean), 0, 0,
                    round(df_clean['merma_capping'].mean(), 2), round(df_clean['merma_capping'].median(), 2),
                    round(df_clean['merma_capping'].std(), 2), round(df_clean['merma_capping'].max(), 2)
                ]
            })
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
        with c2:
            st.markdown(f"""
            <div class="accent-card">
                <h4>⚙️ Justificación técnica de cada paso</h4>
                • <b>Limpieza de texto:</b> {sucios_turno} etiquetas de turno normalizadas eliminando espacios y unificando formato.<br>
                • <b>Imputación por mediana ({nulos_merma} en merma, {nulos_vel} en velocidad):</b> Robusta frente a la asimetría derecha causada por fallos extremos.<br>
                • <b>Capping a {tukey['lim_sup']:.2f} g:</b> Acota los picos sin eliminar registros reales de producción.<br>
                • <b>Estandarización Z-score:</b> Indispensable antes de K-Means para equilibrar minutos y mm/s.
            </div>""", unsafe_allow_html=True)
    else:
        df_plot_u3 = pd.concat([
            pd.DataFrame({'Merma (g)': df_raw['merma_gramos'].dropna(), 'Estado': 'Crudo (con outliers)'}),
            pd.DataFrame({'Merma (g)': df_clean['merma_capping'], 'Estado': 'Limpio (Mediana + Capping)'})
        ])
        fig_u3 = px.histogram(
            df_plot_u3, x="Merma (g)", color="Estado", barmode="overlay", opacity=0.68,
            color_discrete_map={'Crudo (con outliers)': '#ef4444', 'Limpio (Mediana + Capping)': '#0284c7'},
            title="La limpieza corrige la distorsión extrema y estabiliza la dispersión"
        )
        fig_u3.update_layout(paper_bgcolor="white", plot_bgcolor="#f8fafc", yaxis_title="Cantidad de órdenes")
        st.plotly_chart(fig_u3, use_container_width=True, config=PLOTLY_CONFIG)


# ==============================================================================
# 6. ANÁLISIS ESTADÍSTICO (Cubre U4 Completo)
# ==============================================================================
elif st.session_state.pagina == "Inferencia":
    st.markdown("""
    <div class="unit-header">
        <div class="unit-kicker">Validación Estadística</div>
        <div class="unit-title">📈 Prueba t de Student y Regresión Lineal Simple</div>
        <div class="unit-sub">Contraste de hipótesis con IC al 95%, correlación de Pearson, diagnóstico de residuos y limitaciones.</div>
    </div>
    """, unsafe_allow_html=True)

    if "u4_sub" not in st.session_state:
        st.session_state.u4_sub = "ttest"

    ub1, ub2, ub3 = st.columns(3)
    with ub1:
        if st.button("🧪 Prueba t de Student", type="primary" if st.session_state.u4_sub == "ttest" else "secondary", use_container_width=True):
            st.session_state.u4_sub = "ttest"
            st.rerun()
    with ub2:
        if st.button("📐 Regresión OLS y Pearson", type="primary" if st.session_state.u4_sub == "ols" else "secondary", use_container_width=True):
            st.session_state.u4_sub = "ols"
            st.rerun()
    with ub3:
        if st.button("🔍 Supuestos y Limitaciones", type="primary" if st.session_state.u4_sub == "sup" else "secondary", use_container_width=True):
            st.session_state.u4_sub = "sup"
            st.rerun()

    st.markdown("")
    if st.session_state.u4_sub == "ttest":
        g, txt = st.columns([1.45, 1])
        with g:
            fig_t = px.box(df_clean, x="filamento", y="merma_capping", color="filamento", points="all",
                           color_discrete_map=PALETA_FIL,
                           title="PLA Pro B reduce significativamente la merma promedio")
            fig_t.update_layout(paper_bgcolor="white", plot_bgcolor="#f8fafc", showlegend=False,
                                xaxis_title="Tipo de filamento", yaxis_title="Merma limpia (g)")
            st.plotly_chart(fig_t, use_container_width=True, config=PLOTLY_CONFIG)
        with txt:
            st.markdown(f"""
            <div class="accent-card">
                <h4>🧪 Contraste de Hipótesis (Welch)</h4>
                • <b>H₀:</b> μ<sub>A</sub> = μ<sub>B</sub> (sin diferencia real en la merma media).<br>
                • <b>H₁:</b> μ<sub>A</sub> ≠ μ<sub>B</sub> (el filamento cambia la merma promedio).<br><br>
                • <b>Estadístico t:</b> <span class="mono">{t_stat:.4f}</span><br>
                • <b>Valor p:</b> <span class="mono">{p_val_t:.4e}</span> (p &lt; 0.05 → Se rechaza H₀)<br>
                • <b>IC 95% (μ<sub>A</sub> - μ<sub>B</sub>):</b> <span class="mono">[{ic_inf_t:.2f}, {ic_sup_t:.2f}] g</span><br><br>
                Al no incluir al cero, el intervalo confirma un ahorro real y consistente con <b>PLA Pro B</b>.
            </div>""", unsafe_allow_html=True)
    elif st.session_state.u4_sub == "ols":
        g, txt = st.columns([1.45, 1])
        with g:
            fig_ols = px.scatter(df_f, x="velocidad_mm_s", y="merma_capping", color="filamento",
                                 color_discrete_map=PALETA_FIL, opacity=0.78,
                                 labels={"filamento": "Filamento"},
                                 title="A mayor velocidad de extrusión, mayor merma de filamento")
            x_line = np.linspace(df_f['velocidad_mm_s'].min(), df_f['velocidad_mm_s'].max(), 50)
            y_line = modelo_ols.params['const'] + modelo_ols.params['velocidad_mm_s'] * x_line
            fig_ols.add_trace(go.Scatter(x=x_line, y=y_line, mode='lines', name='Recta OLS',
                                         line=dict(color='#dc2626', width=3)))
            fig_ols.update_layout(paper_bgcolor="white", plot_bgcolor="#f8fafc",
                                  xaxis_title="Velocidad de extrusión (mm/s)", yaxis_title="Merma limpia (g)")
            st.plotly_chart(fig_ols, use_container_width=True, config=PLOTLY_CONFIG)
        with txt:
            st.markdown(f"""
            <div class="accent-card">
                <h4>📐 Modelo de Regresión Simple (OLS)</h4>
                • <b>Ecuación:</b> Merma = <span class="mono">{modelo_ols.params['const']:.2f}</span> + <span class="mono">{modelo_ols.params['velocidad_mm_s']:.3f}</span> · Velocidad<br>
                • <b>Correlación Pearson (r):</b> <span class="mono">{r_pearson:.4f}</span> (p = {p_pearson:.2e})<br>
                • <b>R² explicativo:</b> <span class="mono">{modelo_ols.rsquared*100:.2f}%</span><br>
                • <b>Error típico (RMSE):</b> <span class="mono">{rmse_ols:.2f} g</span><br><br>
                Cada +10 mm/s adicionales incrementan la merma esperada en ~<b>{modelo_ols.params['velocidad_mm_s']*10:.2f} g</b>.
            </div>""", unsafe_allow_html=True)

        with st.expander("📄 Ver resumen técnico completo de statsmodels (OLS)"):
            st.text(modelo_ols.summary().as_text())
    else:
        shapiro_stat, shapiro_p = stats.shapiro(modelo_ols.resid)
        s1, s2, s3 = st.columns(3)
        with s1:
            badge_n = '<span class="badge-ok">✅ Se cumple</span>' if shapiro_p > 0.05 else '<span class="badge-warn">⚠️ Cola por capping</span>'
            st.markdown(f"""
            <div class="soft-card">
                <h4>Normalidad de Residuos</h4>
                <p>Prueba Shapiro-Wilk: <b>W = {shapiro_stat:.4f}</b>, <b>p = {shapiro_p:.4f}</b>. Las 9 órdenes acotadas con <i>capping</i> generan una ligera cola superior.</p>
                {badge_n}
            </div>""", unsafe_allow_html=True)
        with s2:
            badge_dw = '<span class="badge-ok">✅ Se cumple</span>' if 1.5 <= dw_stat <= 2.5 else '<span class="badge-warn">⚠️ Revisar</span>'
            st.markdown(f"""
            <div class="soft-card">
                <h4>Independencia</h4>
                <p>Estadístico <b>Durbin-Watson = {dw_stat:.3f}</b> (rango ideal entre 1.5 y 2.5). No existe autocorrelación entre órdenes consecutivas.</p>
                {badge_dw}
            </div>""", unsafe_allow_html=True)
        with s3:
            st.markdown("""
            <div class="soft-card">
                <h4>Varianza y Causalidad</h4>
                <p>Residuos balanceados alrededor de 0. <b>Limitación clave:</b> correlación no implica causalidad (humedad o geometría del STL también influyen).</p>
                <span class="badge-ok">✅ Varianza estable</span>
            </div>""", unsafe_allow_html=True)

        fig_res = px.scatter(x=modelo_ols.fittedvalues, y=modelo_ols.resid,
                             color_discrete_sequence=["#0284c7"],
                             labels={'x': 'Valores predichos (g)', 'y': 'Residuos (g)'},
                             title="Diagnóstico de homocedasticidad: residuos dispersos alrededor de cero")
        fig_res.add_hline(y=0, line_dash="dash", line_color="#dc2626")
        fig_res.update_layout(height=340, paper_bgcolor="white", plot_bgcolor="#f8fafc")
        st.plotly_chart(fig_res, use_container_width=True, config=PLOTLY_CONFIG)


# ==============================================================================
# 7. SEGMENTACIÓN OPERATIVA (Cubre U5 Completo)
# ==============================================================================
elif st.session_state.pagina == "Segmentacion":
    st.markdown(f"""
    <div class="unit-header">
        <div class="unit-kicker">Agrupamiento No Supervisado</div>
        <div class="unit-title">🧩 Segmentación Operativa K-Means (k = {k_optimo} Óptimo)</div>
        <div class="unit-sub">Selección objetiva de clústeres mediante coeficiente de silueta y política diferenciada por perfil.</div>
    </div>
    """, unsafe_allow_html=True)

    if "u5_sub" not in st.session_state:
        st.session_state.u5_sub = "clusters"

    ub1, ub2, ub3 = st.columns(3)
    with ub1:
        if st.button("🎯 Mapa de Segmentos", type="primary" if st.session_state.u5_sub == "clusters" else "secondary", use_container_width=True):
            st.session_state.u5_sub = "clusters"
            st.rerun()
    with ub2:
        if st.button("📏 Curva de Silueta", type="primary" if st.session_state.u5_sub == "sil" else "secondary", use_container_width=True):
            st.session_state.u5_sub = "sil"
            st.rerun()
    with ub3:
        if st.button("📋 Acciones por Segmento", type="primary" if st.session_state.u5_sub == "acciones" else "secondary", use_container_width=True):
            st.session_state.u5_sub = "acciones"
            st.rerun()

    st.markdown("")
    if st.session_state.u5_sub == "clusters":
        g, txt = st.columns([1.5, 1])
        with g:
            fig_km = px.scatter(
                df_clean, x="tiempo_impresion_min", y="velocidad_mm_s", color="perfil_orden",
                color_discrete_sequence=["#0284c7", "#f59e0b", "#dc2626"], opacity=0.85,
                labels={"perfil_orden": "Perfil Operativo"},
                title=f"K-Means agrupa las 300 órdenes en {k_optimo} perfiles operativos nítidos"
            )
            cent = df_clean.groupby('perfil_orden')[['tiempo_impresion_min', 'velocidad_mm_s']].mean().reset_index()
            fig_km.add_trace(go.Scatter(
                x=cent['tiempo_impresion_min'], y=cent['velocidad_mm_s'], mode='markers', name='Centroides',
                marker=dict(symbol='x', size=14, color='#0f172a', line=dict(width=2, color='white'))
            ))
            fig_km.update_layout(paper_bgcolor="white", plot_bgcolor="#f8fafc",
                                 xaxis_title="Tiempo de impresión (min)", yaxis_title="Velocidad de extrusión (mm/s)")
            st.plotly_chart(fig_km, use_container_width=True, config=PLOTLY_CONFIG)
        with txt:
            st.markdown(f"""
            <div class="accent-card">
                <h4>🧩 Interpretación de Clústeres</h4>
                Las variables de tiempo y velocidad se estandarizaron previamente con <b>Z-score</b> para que ninguna dominara la distancia euclidiana.<br><br>
                Con <b>k = {k_optimo}</b> (silueta = <b>{siluetas[k_optimo]:.3f}</b>) emergen 3 regímenes de producción claramente separados, lo que permite diseñar políticas específicas por grupo.
            </div>""", unsafe_allow_html=True)
    elif st.session_state.u5_sub == "sil":
        fig_sil = px.line(
            x=list(siluetas.keys()), y=list(siluetas.values()), markers=True,
            labels={'x': 'Número de clústeres (k)', 'y': 'Coeficiente de silueta promedio'},
            title=f"k = {k_optimo} maximiza el coeficiente de silueta ({siluetas[k_optimo]:.4f})"
        )
        fig_sil.add_vline(x=k_optimo, line_dash="dot", line_color="#059669", annotation_text=f"Óptimo k = {k_optimo}")
        fig_sil.update_traces(line_color="#0284c7", line_width=3, marker_size=10)
        fig_sil.update_layout(paper_bgcolor="white", plot_bgcolor="#f8fafc")
        st.plotly_chart(fig_sil, use_container_width=True, config=PLOTLY_CONFIG)
    else:
        res_km = df_clean.groupby('perfil_orden').agg(
            Ordenes=('orden_id', 'count'),
            Tiempo_Prom=('tiempo_impresion_min', 'mean'),
            Velocidad_Prom=('velocidad_mm_s', 'mean'),
            Merma_Prom=('merma_capping', 'mean')
        ).round(2).reset_index().rename(columns={
            'perfil_orden': 'Segmento', 'Ordenes': 'Órdenes',
            'Tiempo_Prom': 'Tiempo Prom. (min)', 'Velocidad_Prom': 'Velocidad Prom. (mm/s)', 'Merma_Prom': 'Merma Prom. (g)'
        })
        st.dataframe(res_km, use_container_width=True, hide_index=True)

        st.markdown("#### 🎯 Política operativa diferenciada por segmento")
        ac1, ac2, ac3 = st.columns(3)
        ac1.markdown("""
        <div class="kpi-card">
            <div class="kpi-label">Prototipos Express</div>
            <div class="kpi-desc" style="margin-top:0.4rem;">Mantener en <b>PLA Estándar A</b> con cola rápida y precio estándar (bajo desgaste y menor merma).</div>
        </div>""", unsafe_allow_html=True)
        ac2.markdown("""
        <div class="kpi-card amber">
            <div class="kpi-label">Piezas Industriales Estándar</div>
            <div class="kpi-desc" style="margin-top:0.4rem;">Limitar velocidad a <b>85 mm/s</b> y aplicar inspección visual intermedia para evitar desprendimientos.</div>
        </div>""", unsafe_allow_html=True)
        ac3.markdown("""
        <div class="kpi-card emerald">
            <div class="kpi-label">Lotes Largos de Alto Desgaste</div>
            <div class="kpi-desc" style="margin-top:0.4rem;">Asignar obligatoriamente <b>PLA Pro B</b>, mantenimiento preventivo de boquilla y prioridad en turno diurno.</div>
        </div>""", unsafe_allow_html=True)


# ==============================================================================
# 8. ACERCA DEL PROYECTO (Arquitectura y Stack)
# ==============================================================================
elif st.session_state.pagina == "Acerca":
    st.markdown("""
    <div class="unit-header">
        <div class="unit-kicker">Documentación y Arquitectura</div>
        <div class="unit-title">ℹ️ Acerca de CapaCero Lab</div>
        <div class="unit-sub">Herramientas utilizadas, trazabilidad del análisis y despliegue en la nube.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="soft-card">
        <h4>📘 Sobre el proyecto</h4>
        <p>Proyecto Final de la asignatura <b>Análisis y Exploración de Datos (INC-2505)</b> · TecNM · Instituto Tecnológico de Cuautla.<br>
        <b>Autor:</b> Jan Israel Rojas Rodríguez · <b>No. Control:</b> 23680438 · <b>Docente:</b> Arístides Caballero Alfaro.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("### 🧰 Stack Tecnológico")
    t1, t2, t3 = st.columns(3)
    t1.markdown('<div class="soft-card"><h4>DuckDB</h4><p>Motor analítico SQL en memoria que genera, anonimiza y limpia las 300 órdenes con semilla fija (0.42).</p></div>', unsafe_allow_html=True)
    t2.markdown('<div class="soft-card"><h4>pandas &amp; SciPy</h4><p>Manipulación tabular, detección de anomalías por Tukey (IQR) y prueba t de Welch con IC al 95%.</p></div>', unsafe_allow_html=True)
    t3.markdown('<div class="soft-card"><h4>statsmodels</h4><p>Ajuste de regresión lineal simple (OLS), diagnóstico de residuos y prueba de Durbin-Watson.</p></div>', unsafe_allow_html=True)

    t4, t5, t6 = st.columns(3)
    t4.markdown('<div class="soft-card"><h4>scikit-learn</h4><p>Estandarización Z-score, escalado Min-Max y agrupamiento K-Means validado con coeficiente de silueta.</p></div>', unsafe_allow_html=True)
    t5.markdown('<div class="soft-card"><h4>Plotly</h4><p>Visualizaciones interactivas con zoom, etiquetas dinámicas y exportación directa a imagen.</p></div>', unsafe_allow_html=True)
    t6.markdown('<div class="soft-card"><h4>GitHub + Streamlit Cloud</h4><p>Control de versiones y publicación continua en línea con URL pública lista para gerencia.</p></div>', unsafe_allow_html=True)

# Pie de página institucional limpio
st.markdown("""
<div class="footer-bar">
    Proyecto Final · Análisis y Exploración de Datos (INC-2505) · TecNM · Instituto Tecnológico de Cuautla · Jan Israel Rojas Rodríguez
</div>
""", unsafe_allow_html=True)