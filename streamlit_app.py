# app.py
# -*- coding: utf-8 -*-
import io
import os
import re
import unicodedata
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =========================
# Configuración de página
# =========================
st.set_page_config(
    page_title="Pokédex",
    page_icon="🧭",
    layout="wide"
)

# =========================
# Utilidades de carga/limpieza
# =========================
def _try_read_csv(src):
    """
    Lee CSV desde ruta local, file_uploader o URL (http/https).
    Intenta utf-8 y si falla prueba latin1.
    """
    def _read(buf, **kw):
        try:
            return pd.read_csv(buf, **kw)
        except Exception:
            return pd.read_csv(buf, encoding="latin1", **{k: v for k, v in kw.items() if k != "encoding"})

    # URL
    if isinstance(src, str) and re.match(r"^https?://", src, re.I):
        try:
            return _read(src)
        except Exception:
            # algunos raw requieren engine='python'
            return _read(src, engine="python")

    # archivo subido
    if hasattr(src, "read"):
        pos = src.tell()
        data = src.read()
        src.seek(pos)
        try:
            return pd.read_csv(io.BytesIO(data))
        except Exception:
            return pd.read_csv(io.BytesIO(data), encoding="latin1")

    # ruta local
    if isinstance(src, str) and os.path.exists(src):
        try:
            return pd.read_csv(src)
        except Exception:
            return pd.read_csv(src, encoding="latin1")

    raise FileNotFoundError("No se pudo leer el CSV. Verifica la ruta, URL o sube el archivo.")

def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    # recorta espacios y corrige nombres frecuentes (ES/EN)
    df.columns = [c.strip() for c in df.columns]

    col_map = {
        "ID": ["ID", "Id", "id"],
        "Nombre": ["Nombre", "name", "Name", "NOMBRE"],
        "Tipo": ["Tipo", "type", "Type", "TYPE"],
        "Total": ["Total", "total", "TOTAL"],
        "HP": ["HP", "hp", "Hp"],
        "Ataque": ["Ataque", "Attack", "ATK", "Atk"],
        "Defensa": ["Defensa", "Defense", "DEF", "Def"],
        "Sp. Atk": ["Sp. Atk", "Sp Atk", "SpAtk", "Special Attack", "Sp_Attack", "Sp Atack", "SpAtk"],
        "Sp. Def": ["Sp. Def", "Sp Def", "SpDef", "Special Defense", "Sp_Def", "Sp Defe"],
        "Velocidad": ["Velocidad", "Speed", "SPEED"],
        "País": ["País", "Pais", "PaÃ­s", "Country", "PAÍS", "PAIS"]
    }

    rename_map = {}
    for std, aliases in col_map.items():
        for a in aliases:
            if a in df.columns:
                rename_map[a] = std
                break
    if rename_map:
        df = df.rename(columns=rename_map)

    # crear faltantes si no están
    for must in col_map.keys():
        if must not in df.columns:
            df[must] = np.nan

    # numéricos
    for num_col in ["ID", "Total", "HP", "Ataque", "Defensa", "Sp. Atk", "Sp. Def", "Velocidad"]:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    # arreglos de codificación comunes en País
    df["País"] = df["País"].astype(str).str.strip().replace({
        "MÃ©xico": "México",
        "JapÃ³n": "Japón"
    })

    # normaliza Tipo texto
    df["Tipo"] = df["Tipo"].astype(str).str.strip()

    # nombre limpio
    df["Nombre"] = df["Nombre"].astype(str).str.strip()
    return df

def _split_types(df: pd.DataFrame) -> pd.DataFrame:
    # separa Tipo en Tipo1/Tipo2 con "/"
    t = df["Tipo"].fillna("").astype(str)
    df["Tipo1"] = t.str.split("/", n=1).str[0].str.strip().str.capitalize()
    df["Tipo2"] = t.str.split("/", n=1).str[1].fillna("").str.strip()
    df["Tipo2"] = df["Tipo2"].replace("", "Ninguno").str.capitalize()
    df["DualTipo"] = df["Tipo2"] != "Ninguno"
    df["Llave_Nombre_Tipo"] = df["Nombre"] + " | " + df["Tipo1"] + "/" + df["Tipo2"]
    return df

@st.cache_data(show_spinner=False)
def load_data(src) -> pd.DataFrame:
    df = _try_read_csv(src)
    df = _standardize_columns(df)
    df = _split_types(df)
    return df

def consolidate_forms(df: pd.DataFrame, group_by: str, strategy: str) -> pd.DataFrame:
    """
    group_by: 'Nombre', 'Nombre+Tipo', 'ID'
    strategy: 'Mantener todas', 'Mayor Total', 'Promedios'
    """
    if strategy == "Mantener todas":
        return df.copy()

    if group_by == "Nombre":
        key = "Nombre"
    elif group_by == "Nombre+Tipo":
        key = "Llave_Nombre_Tipo"
    elif group_by == "ID":
        key = "ID"
    else:
        return df.copy()

    num_cols = ["Total", "HP", "Ataque", "Defensa", "Sp. Atk", "Sp. Def", "Velocidad"]
    cat_cols = ["ID", "Nombre", "Tipo", "Tipo1", "Tipo2", "País", "Llave_Nombre_Tipo", "DualTipo"]

    if strategy == "Mayor Total":
        idx = df.groupby(key)["Total"].idxmax()
        return df.loc[idx].reset_index(drop=True)

    if strategy == "Promedios":
        agg_num = df.groupby(key)[num_cols].mean(numeric_only=True)
        first_cat = df.groupby(key)[cat_cols].agg(lambda s: s.iloc[0])
        out = agg_num.merge(first_cat, left_index=True, right_index=True).reset_index(drop=True)
        # orden columnas
        cols = ["ID", "Nombre", "Tipo", "Tipo1", "Tipo2", "País", "Total", "HP", "Ataque", "Defensa", "Sp. Atk", "Sp. Def", "Velocidad", "DualTipo"]
        out = out[[c for c in cols if c in out.columns]]
        return out

    return df.copy()

# =========================
# Sidebar: origen de datos y filtros
# =========================
st.sidebar.title("🎛️ Controles")

# 1) Ruta por defecto según tu indicación:
default_path = "data/pokedex_enriquecida.csv"

# 2) Permite pegar URL Raw (opcional) o cambiar la ruta:
url_or_path = st.sidebar.text_input("Ruta local o URL (Raw) del CSV", value=default_path)

# 3) También permite subir el archivo:
uploaded = st.sidebar.file_uploader("O sube tu CSV", type=["csv"])

# Carga con prioridad: archivo subido > ruta/URL > default
if uploaded is not None:
    df = load_data(uploaded)
else:
    df = load_data(url_or_path)

# Consolidación de formas (p. ej. Charizard con varias formas)
st.sidebar.markdown("### 🔄 Consolidación de formas")
group_by = st.sidebar.selectbox("Agrupar por", ["Nombre", "Nombre+Tipo", "ID"], index=0)
strategy = st.sidebar.selectbox("Estrategia", ["Mantener todas", "Mayor Total", "Promedios"], index=1)
work = consolidate_forms(df, group_by, strategy)

# Filtros
st.sidebar.markdown("### 🔎 Filtros")
paises = sorted(work["País"].dropna().unique().tolist())
tipos_all = sorted(set(work["Tipo1"].dropna().unique().tolist() + work["Tipo2"].dropna().unique().tolist()))
if "Ninguno" in tipos_all:
    tipos_all.remove("Ninguno")

sel_paises = st.sidebar.multiselect("País", options=paises, default=paises)
sel_tipos = st.sidebar.multiselect("Tipos (en Tipo1 o Tipo2)", options=tipos_all, default=[])
solo_duales = st.sidebar.toggle("Solo duales (dos tipos)", value=False)
nombre_q = st.sidebar.text_input("Buscar por nombre", value="").strip()

# Rango Total
if work["Total"].notna().any():
    min_total = int(work["Total"].min())
    max_total = int(work["Total"].max())
else:
    min_total, max_total = 0, 1000
r_total = st.sidebar.slider("Rango de Total", min_total, max_total, (min_total, max_total), step=1)

# Aplicar filtros
mask = pd.Series(True, index=work.index)
if sel_paises:
    mask &= work["País"].isin(sel_paises)
if sel_tipos:
    mask &= (work["Tipo1"].isin(sel_tipos)) | (work["Tipo2"].isin(sel_tipos))
if solo_duales:
    mask &= work["DualTipo"] == True
if nombre_q:
    mask &= work["Nombre"].astype(str).str.contains(nombre_q, case=False, na=False)
mask &= work["Total"].between(r_total[0], r_total[1], inclusive="both")

f = work[mask].copy()

# =========================
# Encabezado + KPIs
# =========================
st.title("🧭 Pokédex")
st.caption("Explora, filtra y compara Pokémon con datos en español. Lectura por defecto: data/pokedex_enriquecida.csv")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Pokémon (filtrados)", f"{len(f):,}")
k2.metric("Prom. Total", f"{f['Total'].mean():.1f}" if len(f) else "N/A")
k3.metric("Prom. Velocidad", f"{f['Velocidad'].mean():.1f}" if len(f) else "N/A")
k4.metric("% Duales", f"{(f['DualTipo'].mean()*100):.1f}%" if len(f) else "0.0%")
k5.metric("Países distintos", f"{f['País'].nunique():,}" if len(f) else "0")

st.markdown("---")

# =========================
# Gráfico 1: Distribución por Tipo1
# =========================
c1, c2 = st.columns([1, 1])

with c1:
    st.subheader("Distribución por Tipo primario (Tipo1)")
    t1 = f["Tipo1"].value_counts().reset_index()
    t1.columns = ["Tipo1", "Cantidad"]
    fig1 = px.bar(t1, x="Tipo1", y="Cantidad", text="Cantidad", height=420)
    fig1.update_traces(textposition="outside")
    fig1.update_layout(xaxis_title="", yaxis_title="Cantidad")
    st.plotly_chart(fig1, use_container_width=True)

# =========================
# Gráfico 2: Top N por Total
# =========================
with c2:
    st.subheader("Top por 'Total'")
    n = st.slider("Selecciona N", 5, 30, 10, key="topn")
    top_df = f.sort_values("Total", ascending=False).head(n)
    fig2 = px.bar(
        top_df,
        x="Nombre", y="Total",
        color="Tipo1",
        hover_data=["Tipo", "País", "HP", "Ataque", "Defensa", "Sp. Atk", "Sp. Def", "Velocidad"],
        text="Total",
        height=420
    )
    fig2.update_traces(textposition="outside")
    fig2.update_layout(xaxis_title="", yaxis_title="Total", showlegend=True)
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")

# =========================
# Gráfico 3: Ataque vs Defensa
# =========================
st.subheader("Ataque vs Defensa (tamaño = Velocidad)")
disp = f.dropna(subset=["Ataque", "Defensa"])
fig3 = px.scatter(
    disp,
    x="Ataque", y="Defensa",
    color="Tipo1",
    size="Velocidad",
    hover_name="Nombre",
    hover_data=["Tipo", "País", "Total", "HP", "Sp. Atk", "Sp. Def"],
    height=480
)
fig3.update_layout(xaxis_title="Ataque", yaxis_title="Defensa")
st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")

# =========================
# Gráfico 4: Radar por Pokémon
# =========================
st.subheader("Radar de estadísticas por Pokémon")
cols_radar = ["HP", "Ataque", "Defensa", "Sp. Atk", "Sp. Def", "Velocidad"]
if not f.empty and all(c in f.columns for c in cols_radar):
    opciones = sorted(f["Nombre"].dropna().astype(str).unique().tolist())
    elegido = st.selectbox("Elige un Pokémon", options=opciones)
    row = f.loc[f["Nombre"] == elegido].iloc[0]
    vals = [float(row[c]) if pd.notna(row[c]) else 0 for c in cols_radar]
    radar = go.Figure()
    radar.add_trace(go.Scatterpolar(
        r=vals + [vals[0]],
        theta=[c.upper() for c in cols_radar] + [cols_radar[0].upper()],
        fill='toself',
        name=elegido
    ))
    radar.update_layout(polar=dict(radialaxis=dict(visible=True)), showlegend=False, height=520)
    st.plotly_chart(radar, use_container_width=True)
else:
    st.info("Faltan columnas para el radar (HP, Ataque, Defensa, Sp. Atk, Sp. Def, Velocidad).")

st.markdown("---")

# =========================
# Tabla + descarga
# =========================
st.subheader("Tabla de resultados")
st.dataframe(
    f.sort_values(["Nombre", "Tipo1", "Tipo2", "Total"], ascending=[True, True, True, False]),
    use_container_width=True
)

@st.cache_data
def to_csv_bytes(_df: pd.DataFrame) -> bytes:
    return _df.to_csv(index=False).encode("utf-8")

st.download_button(
    "⬇️ Descargar CSV filtrado",
    data=to_csv_bytes(f),
    file_name="pokedex_filtrada.csv",
    mime="text/csv"
)

with st.expander("ℹ️ Notas"):
    st.markdown("""
- Lectura por defecto: **data/pokedex_enriquecida.csv**. Puedes cambiar a una **URL Raw** o subir el archivo.
- “Consolidación de formas” te deja quedarte con la variante de **mayor Total** o promediar.
- Se corrigen codificaciones comunes de país (ej. *MÃ©xico → México*, *PaÃ­s → País*).
- Usa `@st.cache_data` para acelerar carga y descarga.
""")
