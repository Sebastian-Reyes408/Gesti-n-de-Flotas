import streamlit as st
import pandas as pd
import numpy as np
from streamlit_folium import folium_static
import folium
import io
import datetime

# --- IMPORTACIONES DE MÓDULOS PROPIOS ---
from models.utils.mapagenerador import generar_mapa_rutas
from models.utils.distancias import generar_matriz_distancias
from costos import calcular_impacto_financiero 
from models.vrp_model import resolver_ruteo_avanzado, extraer_rutas, resolver_2e_vrp, resolver_lrp

# 1. CONFIGURACIÓN DE PÁGINA Y ESTILOS UI
st.set_page_config(page_title="FleetOptimizer Pro - SRJ", layout="wide", page_icon="🚚")

# ESTILOS ADAPTATIVOS LIGHT/DARK MODE
st.markdown("""
    <style>
    /* Uso de variables nativas de Streamlit para el fondo principal */
    .main { background-color: var(--background-color); font-family: 'Inter', sans-serif; }
    section[data-testid="stSidebar"] { width: 270px !important; min-width: 270px !important; border-right: 1px solid rgba(128, 128, 128, 0.2); }
    
    /* Tarjetas de Métricas (KPIs) - Transparentes y adaptables */
    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        padding: 20px; 
        border-radius: 16px; 
        border: 1px solid rgba(128, 128, 128, 0.2); 
        border-top: 4px solid #f59e0b; 
        box-shadow: 0 4px 15px -3px rgba(0, 0, 0, 0.1);
        display: flex; flex-direction: column; justify-content: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stMetric"]:hover { 
        transform: translateY(-3px); 
        box-shadow: 0 10px 20px -5px rgba(0, 0, 0, 0.2); 
    }
    [data-testid="stMetricLabel"] { font-size: 0.9rem !important; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-color); opacity: 0.7; }
    [data-testid="stMetricValue"] { font-size: 1.8rem !important; font-weight: 900; margin-top: 5px; color: var(--text-color); }
    
    /* Tarjeta de Vehículo (Manifiesto) */
    .vehicle-card { 
        background-color: var(--secondary-background-color); 
        border-left: 6px solid #3b82f6; 
        padding: 22px; 
        border-radius: 12px; 
        margin-bottom: 25px; 
        box-shadow: 0 4px 10px rgba(0,0,0,0.1); 
        border: 1px solid rgba(128, 128, 128, 0.2);
        color: var(--text-color);
    }
    .vehicle-card h3 { font-weight: 800; font-size: 1.3rem; margin: 0; color: var(--text-color); }
    
    /* Píldoras de Estado (Semitransparentes para ambos temas) */
    .status-pill { 
        padding: 6px 14px; border-radius: 20px; font-size: 11px; font-weight: 700; 
        background-color: rgba(34, 197, 94, 0.15); color: #22c55e; text-transform: uppercase; 
        letter-spacing: 0.5px; border: 1px solid rgba(34, 197, 94, 0.3);
    }
    
    /* Tarjetas de Nodos (Secuencia de ruta) */
    .node-card { 
        text-align: center; padding: 15px 10px; background-color: var(--secondary-background-color); 
        border-radius: 12px; border: 1px solid rgba(128, 128, 128, 0.2); 
        min-height: 115px; 
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        transition: all 0.2s ease;
        color: var(--text-color);
    }
    .node-card:hover { 
        border-color: rgba(128, 128, 128, 0.5); 
        transform: scale(1.03); 
        box-shadow: 0 8px 15px rgba(0,0,0,0.1); 
    }
    
    /* Alerta de Relevo Operativo */
    .relief-alert { 
        background-color: rgba(234, 88, 12, 0.1); 
        border-left: 5px solid #ea580c; 
        color: var(--text-color); padding: 16px; border-radius: 8px; 
        margin-top: 5px; margin-bottom: 25px; font-size: 13px; font-weight: 600; 
    }
    
    /* Botones primarios */
    .stButton > button[kind="primary"] {
        background-color: #2563eb; color: white; border-radius: 8px; font-weight: 600; 
        padding: 0.5rem 1rem; transition: all 0.3s ease; border: none;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #1d4ed8; box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25); transform: translateY(-1px); color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# --- DICCIONARIOS DE TRADUCCIÓN PARA OR-TOOLS (AMPLIADOS) ---
# --- DICCIONARIOS DE TRADUCCIÓN PARA OR-TOOLS (NOMBRES ACADÉMICOS) ---
dict_heur = {
    "Automático (Motor OR-Tools)": "AUTOMATIC",
    "Vecino Más Cercano (Arco Secuencial)": "PATH_CHEAPEST_ARC",
    "Algoritmo de Ahorros (Clarke & Wright)": "SAVINGS",
    "Arco Global Más Barato (Visión Panorámica)": "GLOBAL_CHEAPEST_ARC",
    "Inserción Paralela Más Barata": "PARALLEL_CHEAPEST_INSERTION",
    "Inserción Local Más Barata": "LOCAL_CHEAPEST_INSERTION",
    "Algoritmo de Christofides": "CHRISTOFIDES"
}

dict_meta = {
    "Automático (Motor OR-Tools)": "AUTOMATIC",
    "Búsqueda Local Guiada (GLS - Óptimo Global)": "GUIDED_LOCAL_SEARCH",
    "Búsqueda Tabú (Tabu Search)": "TABU_SEARCH",
    "Búsqueda Tabú por Función Objetivo": "OBJECTIVE_TABU_SEARCH",
    "Recocido Simulado (Simulated Annealing)": "SIMULATED_ANNEALING",
    "Descenso Codicioso (Greedy - Óptimo Local)": "GREEDY_DESCENT"
}

# 2. BARRA LATERAL: PARAMETRIZACIÓN
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2830/2830305.png", width=80)
st.sidebar.title("Panel de Control")

modelo_seleccionado = st.sidebar.selectbox("Modelo Logístico:", [
    "TSP (Agente Viajero)", "M-TSP (Múltiples Agentes)", "OVRP (Ruteo sin Retorno)",
    "CVRP (Capacidad Limitada)", "DCVRP (Capacidad y Distancia)", "VRPHF (Flota Heterogénea)",
    "TDVRP (Condiciones de Tráfico)", "2E-VRP (Dos Niveles)", "MDVRP (Múltiples Depósitos)",
    "LRP (Localización-Ruteo)", "VRPTW (Ventanas de Tiempo)", "CVRPTW (Capacidad + Ventanas)",
    "VRPPD (Recogida y Entrega)", "SDVRP (Entregas Divididas)"
])

st.sidebar.divider()
heuristica_ui = st.sidebar.selectbox("Heurística de Construcción:", list(dict_heur.keys()))
metaheuristica_ui = st.sidebar.selectbox("Metaheurística de Mejora:", list(dict_meta.keys()))

st.sidebar.divider()
st.sidebar.subheader("📥 Cargar Base de Datos")
archivo_excel = st.sidebar.file_uploader("Importar Excel (Opcional)", type=["xlsx"])
if archivo_excel:
    st.sidebar.caption("💡 Se utilizarán los datos del archivo subido en lugar de la plantilla predeterminada.")

st.title("🚚 FleetOptimizer Pro: SRJ Logístico")
st.markdown("---")

# --- DATOS PRELIMINARES RESTAURADOS (Con Licencia, SOAT, Tecno, Combustible y Propiedad) ---
data_personal_default = {
    "ID_Conductor": ["C_001", "C_002", "C_003", "C_004", "C_005", "C_006", "C_007", "C_008", "C_009", "C_010", "C_011", "C_012", "C_013", "C_014", "C_015", "C_016"],
    "Nombre": ["Carlos Mendoza", "Luis Barrios", "Ana Silva", "Jorge Perez", "Pedro Navaja", "Maria Gomez", "Juan Diaz", "Luisa Castro", "Miguel Rojas", "Sofia Vargas", "Diego Ruiz", "Elena Santos", "Andres Cruz", "Camila Vega", "Hector Gil", "Paola Luna"],
    "Rol": ["Titular", "Titular", "Titular", "Titular", "Sustituto", "Sustituto", "Sustituto", "Sustituto", "Titular", "Titular", "Titular", "Titular", "Sustituto", "Sustituto", "Sustituto", "Sustituto"],
    "Licencia_Vence": ["2027-05-10", "2026-12-22", "2028-01-30", "2027-11-15", "2027-08-15", "2026-09-10", "2027-03-20", "2028-05-05"] * 2,
    "Turno_Inicio": ["06:00"]*8 + ["14:00"]*8,
    "Turno_Fin": ["14:00"]*8 + ["22:00"]*8
}

data_nodos_default = {
    "ID_Nodo": ["DEP_CENTRAL", "C_GETSEMANI", "C_BOCAGRANDE", "C_MANGA", "C_PIE_POPA", "C_CRESPO", "C_BAZURTO", "C_SAN_DIEGO", "C_MAMONAL", "C_MARBELLA", "C_CABRERO"],
    "Tipo": ["Deposito", "Cliente", "Cliente", "Cliente", "Cliente", "Cliente", "Cliente", "Cliente", "Cliente", "Cliente", "Cliente"],
    "Latitud": [10.4125, 10.4225, 10.3995, 10.4150, 10.4180, 10.4450, 10.4080, 10.4280, 10.3340, 10.4320, 10.4350],
    "Longitud": [-75.5034, -75.5461, -75.5562, -75.5350, -75.5250, -75.5180, -75.5210, -75.5450, -75.5120, -75.5300, -75.5350],
    "Demanda": [0, 120, 85, 90, 110, 65, 100, 45, 80, 55, 40],
    "Ventana_Inicio": [0, 480, 500, 600, 480, 540, 660, 480, 720, 500, 600],
    "Ventana_Fin": [1440, 1000, 700, 900, 1000, 800, 1000, 700, 1140, 900, 1000],
    "Costo_Apertura": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

data_flota_default = {
    "ID_Vehiculo": ["CAMION_01", "CAMION_02", "VAN_01", "MOTO_01"],
    "Tipo_Vehiculo": ["Furgón", "Furgón", "Vans", "Motocicleta"],
    "Propiedad": ["Propio", "Subcontratado", "Propio", "Propio"],
    "Combustible": ["Diesel", "Diesel", "Gasolina", "Gasolina"],
    "SOAT_Vence": ["2026-12-15", "2026-10-20", "2026-08-10", "2026-11-05"],
    "Tecno_Vence": ["2026-11-30", "2026-09-05", "2026-07-25", "2026-10-15"],
    "Capacidad": [450, 450, 200, 60],
    "Costo_Fijo": [120000, 120000, 60000, 30000],
    "Costo_Var_Km": [2500, 2500, 1300, 800],
    "Nodo_Inicio": ["DEP_CENTRAL", "DEP_CENTRAL", "DEP_CENTRAL", "DEP_CENTRAL"],
    "Nodo_Fin": ["DEP_CENTRAL", "DEP_CENTRAL", "DEP_CENTRAL", "DEP_CENTRAL"],
    "Titular_AM": ["Carlos Mendoza", "Luis Barrios", "Ana Silva", "Jorge Perez"],
    "Sustituto_AM": ["Pedro Navaja", "Maria Gomez", "Juan Diaz", "Luisa Castro"],
    "Titular_PM": ["Miguel Rojas", "Sofia Vargas", "Diego Ruiz", "Elena Santos"],
    "Sustituto_PM": ["Andres Cruz", "Camila Vega", "Hector Gil", "Paola Luna"]
}

# --- LÓGICA DE IMPORTACIÓN DE EXCEL ---
if archivo_excel:
    try:
        df_cond_base = pd.read_excel(archivo_excel, sheet_name="Personal")
        df_nodos_base = pd.read_excel(archivo_excel, sheet_name="Nodos")
        df_vehiculos_base = pd.read_excel(archivo_excel, sheet_name="Flota")
        st.sidebar.success("✅ Excel cargado correctamente.")
    except Exception as e:
        st.sidebar.error("❌ Error leyendo Excel. Asegúrate de tener las pestañas 'Personal', 'Nodos' y 'Flota'.")
        df_cond_base = pd.DataFrame(data_personal_default)
        df_nodos_base = pd.DataFrame(data_nodos_default)
        df_vehiculos_base = pd.DataFrame(data_flota_default)
else:
    df_cond_base = pd.DataFrame(data_personal_default)
    df_nodos_base = pd.DataFrame(data_nodos_default)
    df_vehiculos_base = pd.DataFrame(data_flota_default)

# 3. GESTIÓN DE BASES DE DATOS (Interfaz)
tab_clientes, tab_flota, tab_conductores, tab_mapabase = st.tabs(["📍 Nodos", "🚛 Flota", "👷 Personal", "🗺️ Visión de Red"])

with tab_conductores:
    df_cond_raw = st.data_editor(df_cond_base, num_rows="dynamic", use_container_width=True)
    listado_personal = df_cond_raw['Nombre'].tolist()

with tab_clientes:
    df_nodos_raw = st.data_editor(df_nodos_base, num_rows="dynamic", use_container_width=True)

with tab_flota:
    df_vehiculos_raw = st.data_editor(df_vehiculos_base, num_rows="dynamic", use_container_width=True, column_config={
        "Titular_AM": st.column_config.SelectboxColumn("Titular AM (06-14)", options=listado_personal),
        "Sustituto_AM": st.column_config.SelectboxColumn("Sustituto AM (06-14)", options=listado_personal),
        "Titular_PM": st.column_config.SelectboxColumn("Titular PM (14-22)", options=listado_personal),
        "Sustituto_PM": st.column_config.SelectboxColumn("Sustituto PM (14-22)", options=listado_personal)
    })

# === LIMPIEZA ANTI-ERRORES Y CONVERSIÓN DE TIEMPOS ===
df_nodos_full = df_nodos_raw.dropna(subset=['ID_Nodo']).reset_index(drop=True)
df_nodos_full['Latitud'] = pd.to_numeric(df_nodos_full['Latitud'].astype(str).str.replace(',', '.'), errors='coerce')
df_nodos_full['Longitud'] = pd.to_numeric(df_nodos_full['Longitud'].astype(str).str.replace(',', '.'), errors='coerce')
df_nodos_full['ID_Nodo'] = df_nodos_full['ID_Nodo'].astype(str).str.strip()

df_vehiculos = df_vehiculos_raw.dropna(subset=['ID_Vehiculo']).reset_index(drop=True)
if 'Nodo_Inicio' in df_vehiculos.columns: df_vehiculos['Nodo_Inicio'] = df_vehiculos['Nodo_Inicio'].astype(str).str.strip()
if 'Nodo_Fin' in df_vehiculos.columns: df_vehiculos['Nodo_Fin'] = df_vehiculos['Nodo_Fin'].astype(str).str.strip()

df_conductores = df_cond_raw.dropna(subset=['ID_Conductor']).reset_index(drop=True)

def time_to_mins(t_str):
    try:
        h, m = map(int, str(t_str).split(':'))
        return h * 60 + m
    except:
        return 1440
if 'Turno_Fin' in df_conductores.columns:
    df_conductores['Turno_Fin_Min'] = df_conductores['Turno_Fin'].apply(time_to_mins)

with tab_mapabase:
    m_base = folium.Map(location=[10.41, -75.52], zoom_start=13)
    for _, r in df_nodos_full.iterrows():
        c = 'red' if r['Tipo'] == 'Deposito' else 'blue' if r['Tipo'] == 'Satelite' else 'gray'
        folium.Marker([r['Latitud'], r['Longitud']], popup=f"{r['ID_Nodo']} (Demanda: {r.get('Demanda',0)})", icon=folium.Icon(color=c, icon='home' if r['Tipo']!='Cliente' else 'user')).add_to(m_base)
    folium_static(m_base, width=1050, height=400)

st.subheader("👥 2. Selección de Cuadrilla Operativa")
if 'Nombre' in df_conductores.columns:
    conductores_seleccionados = st.multiselect(
        "Marque los conductores que asistieron a la jornada (Filtro de Asistencia):", 
        options=df_conductores['Nombre'].tolist(), 
        default=df_conductores[df_conductores.get('Rol', '') == 'Titular']['Nombre'].tolist() if 'Rol' in df_conductores.columns else df_conductores['Nombre'].tolist()
    )
else:
    conductores_seleccionados = []

# 4. MOTOR DE EJECUCIÓN
if st.button("🚀 Iniciar Optimización Estratégica", use_container_width=True, type="primary"):
    with st.spinner('Procesando lógica de red y trazado carreteable...'):
        try:
            es_ovrp = "OVRP" in modelo_seleccionado
            
            if modelo_seleccionado in ["2E-VRP (Dos Niveles)", "LRP (Localización-Ruteo)", "MDVRP (Múltiples Depósitos)"]:
                df_nodos_solver = df_nodos_full.copy()
            else:
                df_nodos_solver = df_nodos_full[df_nodos_full['Tipo'].isin(['Deposito', 'Cliente'])].reset_index(drop=True)
            
            id_to_idx = {str(id_n): i for i, id_n in enumerate(df_nodos_solver['ID_Nodo'])}
            
            matriz_real = generar_matriz_distancias(df_nodos_solver, modo="distancia") 
            matriz_t_segundos = generar_matriz_distancias(df_nodos_solver, modo="tiempo") 
            matriz_t = np.ceil(matriz_t_segundos / 60.0).astype(int)
            
            matriz_calc = matriz_real.copy()
            matriz_tiempos_calc = matriz_t.copy()

            num_v = len(df_vehiculos)
            demandas = df_nodos_solver['Demanda'].fillna(0).astype(int).tolist()
            capacidades = df_vehiculos['Capacidad'].fillna(0).astype(int).tolist()
            costos_var = df_vehiculos['Costo_Var_Km'].fillna(0.0).astype(float).tolist()
            costos_fijos = df_vehiculos.get('Costo_Fijo', pd.Series([0]*num_v)).fillna(0).astype(int).tolist()
            
            nodos_inicio = [id_to_idx.get(str(s), 0) for s in df_vehiculos.get('Nodo_Inicio', pd.Series([df_nodos_solver['ID_Nodo'].iloc[0]]*num_v))]
            nodos_fin = [id_to_idx.get(str(e), 0) for e in df_vehiculos.get('Nodo_Fin', pd.Series([df_nodos_solver['ID_Nodo'].iloc[0]]*num_v))]

            if "TSP (Agente" in modelo_seleccionado:
                num_v = 1
                capacidades = [9999999]
                demandas = [0] * len(demandas)
                nodos_inicio, nodos_fin = [nodos_inicio[0]], [nodos_fin[0]]
                costos_var, costos_fijos = [costos_var[0]], [costos_fijos[0]]
            elif "M-TSP" in modelo_seleccionado:
                capacidades = [9999999] * num_v
                demandas = [0] * len(demandas)
            elif "OVRP" in modelo_seleccionado:
                for v_idx in range(num_v):
                    idx_fin = nodos_fin[v_idx]
                    for i in range(len(matriz_calc)):
                        matriz_calc[i][idx_fin] = 0 
                        matriz_tiempos_calc[i][idx_fin] = 0
            elif "TDVRP" in modelo_seleccionado:
                matriz_calc = matriz_tiempos_calc.copy()

            # ASIGNACIÓN DE TRADUCCIÓN PARA EL MOTOR OR-TOOLS
            config = {
                'tipo': modelo_seleccionado, 
                'matriz_distancias': matriz_calc,
                'matriz_distancia_real': matriz_real,
                'matriz_tiempos': matriz_tiempos_calc,
                'demandas': demandas, 'capacidades': capacidades,
                'costos_var': costos_var, 'costos_fijos': costos_fijos,
                'num_vehiculos': num_v, 'nodos_inicio': nodos_inicio, 'nodos_fin': nodos_fin,
                'ventanas': df_nodos_solver[['Ventana_Inicio', 'Ventana_Fin']].fillna(0).values.tolist() if 'Ventana_Inicio' in df_nodos_solver.columns else [],
                'heuristica': dict_heur[heuristica_ui],
                'metaheuristica': dict_meta[metaheuristica_ui],
                'max_distancia': 40000 if "DCVRP" in modelo_seleccionado else 150000
            }

            sedes_lrp, costo_lrp = None, None
            if modelo_seleccionado == "2E-VRP (Dos Niveles)":
                rutas_f = resolver_2e_vrp(config, df_nodos_solver)
            elif modelo_seleccionado == "LRP (Localización-Ruteo)":
                sedes_lrp, rutas_f, costo_lrp = resolver_lrp(config, df_nodos_solver)
            else:
                r, m, s = resolver_ruteo_avanzado(config)
                rutas_f = extraer_rutas(m, r, s, es_ovrp=es_ovrp) if s else None

            if rutas_f:
                met = calcular_impacto_financiero(rutas_f, df_nodos_solver, df_vehiculos, matriz_real)
                st.success("✅ Optimización completada con éxito.")
                
                costo_operativo_final = met['Costo Total ($)']
                if modelo_seleccionado == "LRP (Localización-Ruteo)" and sedes_lrp is not None:
                    costo_apertura = df_nodos_solver.iloc[list(sedes_lrp)]['Costo_Apertura'].sum()
                    costo_operativo_final += costo_apertura
                
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Costo Total Operativo", f"$ {int(costo_operativo_final):,}")
                c2.metric("Kilometraje Proyectado", f"{met['Distancia Total (Km)']:.1f} Km")
                c3.metric("Flota Despachada", len(rutas_f)) 
                c4.metric("Eficiencia Financiera", f"$ {met['Eficiencia ($/Km)']}/Km")

                # RECOLECCIÓN DE DATOS PARA EXPORTACIÓN A EXCEL
                datos_exportacion = []

                t_mapa, t_manif = st.tabs(["🗺️ Mapa Operativo (Carreteable)", "📋 Manifiesto Visual"])
                
                with t_mapa: folium_static(generar_mapa_rutas(df_nodos_solver, rutas_f), width=1100, height=550)
                
                with t_manif:
                    vehiculos_usados = set()
                    for i, ruta in enumerate(rutas_f):
                        if modelo_seleccionado == "2E-VRP (Dos Niveles)":
                            v_idx = 0 if i == 0 else 1 + ((i - 1) % (len(df_vehiculos) - 1)) if len(df_vehiculos) > 1 else 0
                        else:
                            v_idx = i % len(df_vehiculos) # Fallback
                            for j, veh_row in df_vehiculos.iterrows():
                                if j not in vehiculos_usados:
                                    nodo_inicio_veh = id_to_idx.get(str(veh_row.get('Nodo_Inicio', '')).strip(), 0)
                                    if nodo_inicio_veh == ruta[0]:
                                        v_idx = j
                                        vehiculos_usados.add(j)
                                        break
                                        
                        veh = df_vehiculos.iloc[v_idx]
                        
                        # LOGICA DE ASIGNACIÓN
                        titular_am = veh.get('Titular_AM', "N/A")
                        sustituto_am = veh.get('Sustituto_AM', "N/A")
                        esta_titular_am = titular_am in conductores_seleccionados
                        conductor_am_actual = titular_am if esta_titular_am else sustituto_am
                        
                        titular_pm = veh.get('Titular_PM', "N/A")
                        sustituto_pm = veh.get('Sustituto_PM', "N/A")
                        esta_titular_pm = titular_pm in conductores_seleccionados
                        conductor_pm_actual = titular_pm if esta_titular_pm else sustituto_pm
                        
                        # Obtener hora de fin de turno y licencia
                        info_cond = df_conductores[df_conductores.get('Nombre', '') == conductor_am_actual]
                        turno_fin_minutos = info_cond['Turno_Fin_Min'].values[0] if not info_cond.empty else 840
                        licencia_cond = info_cond['Licencia_Vence'].values[0] if not info_cond.empty else 'N/A'
                        
                        # CALCULAR DEMANDA TOTAL DE LA RUTA
                        carga_total_ruta = sum(int(df_nodos_solver.iloc[n].get('Demanda', 0)) for n in ruta)

                        # HTML Transparente y Responsivo
                        st.markdown(f"""
                        <div class="vehicle-card">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <h3 style="margin:0;">🚛 {veh.get('ID_Vehiculo', 'Vehículo')} - {veh.get('Tipo_Vehiculo', 'N/A')}</h3>
                                <span class="status-pill">Despacho Autorizado</span>
                            </div>
                            <hr style="margin: 12px 0; border: 0; border-top: 1px solid rgba(128, 128, 128, 0.2);">
                            <div style="display: flex; gap: 20px; font-size: 13.5px; flex-wrap: wrap; opacity: 0.9;">
                                <div><b>👤 Conductor (AM):</b> {conductor_am_actual} {'(RESPALDO)' if not esta_titular_am else ''}</div>
                                <div><b>🪪 Licencia:</b> {licencia_cond}</div>
                                <div><b>📦 Carga Asignada:</b> <span style="color:#ea580c; font-weight:700;">{carga_total_ruta} und.</span></div>
                                <div><b>🏢 Propiedad:</b> {veh.get('Propiedad', 'N/A')}</div>
                                <div><b>⛽ Combustible:</b> {veh.get('Combustible', 'N/A')}</div>
                                <div><b>🛡️ SOAT:</b> {veh.get('SOAT_Vence', 'N/A')}</div>
                                <div><b>🛠️ Tecno:</b> {veh.get('Tecno_Vence', 'N/A')}</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        tiempo = 360 # 06:00 AM
                        cols = st.columns(len(ruta))
                        necesita_relevo = False
                        minuto_relevo = 0
                        
                        for idx_orden, n_idx in enumerate(ruta):
                            if idx_orden > 0: 
                                tiempo += matriz_tiempos_calc[ruta[idx_orden-1]][n_idx]
                            
                            nodo = df_nodos_solver.iloc[n_idx]
                            demanda_nodo = int(nodo.get('Demanda', 0))
                            es_cliente = nodo.get('Tipo') == "Cliente"
                            
                            ventana_inicio = int(nodo.get('Ventana_Inicio', 0))
                            if tiempo < ventana_inicio and es_cliente:
                                tiempo = ventana_inicio
                                
                            if tiempo > turno_fin_minutos and not necesita_relevo:
                                necesita_relevo = True
                                minuto_relevo = tiempo
                                
                            hora = str(datetime.timedelta(minutes=int(tiempo)))[:-3]
                            conductor_reporte = conductor_pm_actual if tiempo > turno_fin_minutos else conductor_am_actual
                            
                            # ESTADOS DE ENTREGA
                            estado_entrega_visual = "✅ Entregado" if es_cliente else "📍 Base"
                            estado_exportacion = "Entregado" if es_cliente else "Punto de Paso"
                            
                            # GUARDAR PARA EXPORTACIÓN
                            datos_exportacion.append({
                                "Vehículo Asignado": veh.get('ID_Vehiculo', 'N/A'),
                                "Conductor Responsable": conductor_reporte,
                                "Secuencia": f"Paso {idx_orden + 1}",
                                "ID del Nodo": nodo.get('ID_Nodo', 'N/A'),
                                "Tipo de Parada": nodo.get('Tipo', 'N/A'),
                                "Demanda Entregada (Und)": demanda_nodo,
                                "ETA (Hora Llegada)": hora,
                                "Estado Final": estado_exportacion
                            })

                            with cols[idx_orden]:
                                icon = "📦" if es_cliente else "🏠"
                                color = "#ef4444" if nodo.get('Tipo') == "Deposito" else "#3b82f6" if nodo.get('Tipo') == "Satelite" else "var(--text-color)"
                                
                                html_descarga = f'<div style="font-size: 11.5px; color: #10b981; font-weight: 800; margin-top:4px;">Entregado: {demanda_nodo} und.</div>' if demanda_nodo > 0 else ''
                                
                                st.markdown(f"""
                                <div class="node-card">
                                    <div style="font-size: 22px;">{icon}</div>
                                    <div style="font-weight: 800; font-size: 12px; color: {color}; margin-top:5px;">{nodo.get('ID_Nodo', 'N/A')}</div>
                                    <div style="font-size: 11.5px; opacity: 0.8; margin-top: 5px; font-weight: 600;">ETA: {hora} <br> {estado_entrega_visual}</div>
                                    {html_descarga}
                                </div>
                                """, unsafe_allow_html=True)
                            if es_cliente: tiempo += 30
                        
                        if necesita_relevo:
                            hora_relevo = str(datetime.timedelta(minutes=int(minuto_relevo)))[:-3]
                            etiqueta_pm = "(TITULAR PM)" if esta_titular_pm else "(RESPALDO PM)"
                            st.markdown(f'<div class="relief-alert">⚠️ <b>RELEVO OPERATIVO:</b> {conductor_am_actual} ha superado su jornada laboral. El sistema requiere que {conductor_pm_actual} {etiqueta_pm} tome el control a las {hora_relevo}.</div>', unsafe_allow_html=True)
                            
                        st.markdown("<br>", unsafe_allow_html=True)

                # --- LÓGICA DE EXPORTACIÓN A EXCEL ---
                st.markdown("---")
                st.subheader("📊 Exportación y Reporte")
                df_export = pd.DataFrame(datos_exportacion)
                
                buffer = io.BytesIO()
                with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
                    df_export.to_excel(writer, sheet_name='Manifiesto_Despacho', index=False)
                    worksheet = writer.sheets['Manifiesto_Despacho']
                    for i, col in enumerate(df_export.columns):
                        worksheet.set_column(i, i, len(col) + 5)
                        
                st.download_button(
                    label="📥 Exportar Plan de Despacho Operativo (Excel)",
                    data=buffer.getvalue(),
                    file_name=f"Plan_Despacho_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary"
                )

            else:
                st.error("❌ El escenario no es viable matemáticamente. Revise restricciones o capacidad.")
        except Exception as e:
            st.error(f"Error técnico: {e}")