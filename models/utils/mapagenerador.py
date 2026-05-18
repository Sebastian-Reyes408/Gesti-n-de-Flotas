import folium
import requests

def obtener_geometria_osrm(coords_punto_a, coords_punto_b):
    """Llama a OSRM para obtener la ruta carreteable real."""
    url = f"http://router.project-osrm.org/route/v1/driving/{coords_punto_a[1]},{coords_punto_a[0]};{coords_punto_b[1]},{coords_punto_b[0]}?overview=full&geometries=geojson"
    try:
        # AUMENTADO A 15 SEGUNDOS PARA EVITAR LÍNEAS RECTAS POR TIMEOUT
        r = requests.get(url, timeout=15).json()
        if r.get('code') == 'Ok':
            # OSRM devuelve [lon, lat], folium requiere [lat, lon]
            return [[p[1], p[0]] for p in r['routes'][0]['geometry']['coordinates']]
    except:
        pass
    # Fallback a línea recta si la API definitivamente falla
    return [coords_punto_a, coords_punto_b]

def generar_mapa_rutas(df_nodos, rutas):
    """Renderiza el mapa con los marcadores y el trazado carreteable."""
    m = folium.Map(location=[df_nodos['Latitud'].mean(), df_nodos['Longitud'].mean()], zoom_start=13)
    colores = ['blue', 'green', 'purple', 'orange', 'darkred', 'cadetblue']
    
    # Renderizar todos los nodos disponibles en el DataFrame filtrado
    for _, row in df_nodos.iterrows():
        tipo = row.get('Tipo')
        color = 'red' if tipo == 'Deposito' else 'blue' if tipo == 'Satelite' else 'gray'
        icon = 'home' if tipo in ['Deposito', 'Satelite'] else 'user'
        folium.Marker(
            [row['Latitud'], row['Longitud']], 
            popup=f"{row['ID_Nodo']} ({tipo})", 
            icon=folium.Icon(color=color, icon=icon)
        ).add_to(m)
    
    # Trazar rutas calculadas
    for i, ruta in enumerate(rutas):
        color_ruta = colores[i % len(colores)]
        for j in range(len(ruta) - 1):
            p_a = [df_nodos.iloc[ruta[j]]['Latitud'], df_nodos.iloc[ruta[j]]['Longitud']]
            p_b = [df_nodos.iloc[ruta[j+1]]['Latitud'], df_nodos.iloc[ruta[j+1]]['Longitud']]
            
            geometria_calle = obtener_geometria_osrm(p_a, p_b)
            folium.PolyLine(geometria_calle, color=color_ruta, weight=5, opacity=0.8).add_to(m)
            
    return m