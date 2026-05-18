import numpy as np
import requests

def haversine(lat1, lon1, lat2, lon2):
    """Cálculo lineal de respaldo. Verifica que no haya Nones."""
    # Validación extra de seguridad
    if None in [lat1, lon1, lat2, lon2] or np.isnan(lat1) or np.isnan(lon1):
        return 999999 # Valor de penalización si faltan datos
    
    R = 6371.0 # Radio de la Tierra en Km
    phi1, phi2 = np.radians(float(lat1)), np.radians(float(lat2))
    dphi = np.radians(float(lat2) - float(lat1))
    dlam = np.radians(float(lon2) - float(lon1))
    
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def generar_matriz_distancias(df_nodos, modo="distancia"):
    """Genera matriz real con OSRM o usa trigonometría como Plan B."""
    n = len(df_nodos)
    tipo_anotacion = "distance" if modo == "distancia" else "duration"
    
    # 1. Intentar OSRM (Motor Carreteable)
    try:
        coords = ";".join([f"{row['Longitud']},{row['Latitud']}" for _, row in df_nodos.iterrows()])
        url = f"http://router.project-osrm.org/table/v1/driving/{coords}?annotations={tipo_anotacion}"
        response = requests.get(url, timeout=5).json()
        
        if response.get('code') == 'Ok':
            key = 'distances' if modo == "distancia" else 'durations'
            # Se lee como float para soportar NaNs (nulos) si OSRM no encuentra ruta
            matriz = np.array(response[key], dtype=float)
            
            # Defensa anti-crash: reemplazar rutas nulas por un costo restrictivo
            matriz = np.nan_to_num(matriz, nan=999999)
            return matriz.astype(int)
    except Exception as e:
        # Falla silenciosa: si se cae el servidor o hay timeout, pasa al plan B
        pass 

    # 2. Plan B: Haversine manual (Más robusto, no depende de internet)
    matriz_fallback = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                d = haversine(
                    df_nodos.iloc[i]['Latitud'], df_nodos.iloc[i]['Longitud'],
                    df_nodos.iloc[j]['Latitud'], df_nodos.iloc[j]['Longitud']
                )
                # Estimamos tiempo asumiendo tráfico moderado (~30 km/h = 8.33 m/s)
                matriz_fallback[i][j] = int(d * 1000 if modo == "distancia" else (d * 1000) / 8.33)
            
    return matriz_fallback.astype(int)