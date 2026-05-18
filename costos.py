def calcular_impacto_financiero(rutas, df_nodos, df_vehiculos, matriz_distancias):
    """Calcula el costo base de las rutas generadas para los KPIs."""
    costo_total = 0
    distancia_total_m = 0
    
    for i, ruta in enumerate(rutas):
        idx_v = i if i < len(df_vehiculos) else 0
        costo_fijo = df_vehiculos.iloc[idx_v]['Costo_Fijo']
        costo_var_km = float(df_vehiculos.iloc[idx_v]['Costo_Var_Km'])
        
        dist_ruta = 0
        for j in range(len(ruta) - 1):
            dist_ruta += matriz_distancias[ruta[j]][ruta[j+1]]
            
        distancia_total_m += dist_ruta
        costo_total += costo_fijo + ((dist_ruta / 1000.0) * costo_var_km)
    
    dist_km = round(distancia_total_m / 1000.0, 2)
    return {
        "Costo Total ($)": round(costo_total, 2),
        "Distancia Total (Km)": dist_km,
        "Eficiencia ($/Km)": round(costo_total / dist_km, 2) if dist_km > 0 else 0
    }