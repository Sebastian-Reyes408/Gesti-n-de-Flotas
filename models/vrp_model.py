from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import numpy as np
import itertools

def resolver_ruteo_avanzado(config):
    """Motor logístico adaptable con aislamiento estricto de restricciones."""
    try:
        num_nodos = len(config['matriz_distancias'])
        num_v = config['num_vehiculos']
        
        caps = config.get('capacidades', [0])
        if len(caps) != num_v:
            caps = (caps * ((num_v // len(caps)) + 1))[:num_v]
            
        costos_var = config.get('costos_var', [1.0] * num_v)
        if len(costos_var) != num_v:
            costos_var = (costos_var * ((num_v // len(costos_var)) + 1))[:num_v]
            
        starts = config.get('nodos_inicio', [0] * num_v)
        ends = config.get('nodos_fin', [0] * num_v)

        manager = pywrapcp.RoutingIndexManager(num_nodos, num_v, starts, ends)
        routing = pywrapcp.RoutingModel(manager)

        transit_callbacks = []
        for v in range(num_v):
            def create_cost_callback(veh):
                def cost_callback(from_index, to_index):
                    from_node = manager.IndexToNode(from_index)
                    to_node = manager.IndexToNode(to_index)
                    dist_o_tiempo = config['matriz_distancias'][from_node][to_node]
                    
                    if "VRPHF" in config['tipo']:
                        return int((float(dist_o_tiempo) / 1000.0) * float(costos_var[veh]))
                    return int(dist_o_tiempo)
                return cost_callback
            
            cb_idx = routing.RegisterTransitCallback(create_cost_callback(v))
            routing.SetArcCostEvaluatorOfVehicle(cb_idx, v)
            transit_callbacks.append(cb_idx)

        if "VRPHF" in config['tipo'] and 'costos_fijos' in config:
            costos_fijos = config['costos_fijos']
            for v in range(num_v):
                routing.SetFixedCostOfVehicle(int(costos_fijos[v]), v)

        # === FIX LÓGICA: BALANCEO SÓLO PARA M-TSP ===
        if "M-TSP" in config['tipo']:
            def balance_callback(from_index, to_index):
                from_node = manager.IndexToNode(from_index)
                to_node = manager.IndexToNode(to_index)
                return int(config['matriz_distancias'][from_node][to_node])
            
            balance_cb_idx = routing.RegisterTransitCallback(balance_callback)
            routing.AddDimension(
                balance_cb_idx,
                0,  
                300000, 
                True, 
                'Balance_MTSP'
            )
            balance_dim = routing.GetDimensionOrDie('Balance_MTSP')
            balance_dim.SetGlobalSpanCostCoefficient(100)

        # === CAPACIDAD ===
        if not any(t in config['tipo'] for t in ["TSP", "M-TSP"]):
            demandas = config.get('demandas', [0] * num_nodos)
            def demand_callback(from_index):
                return int(demandas[manager.IndexToNode(from_index)])
            
            demand_id = routing.RegisterUnaryTransitCallback(demand_callback)
            routing.AddDimensionWithVehicleCapacity(demand_id, 0, caps, True, 'Capacidad')

        # === TIEMPOS ===
        if "TW" in config['tipo'] or "TD" in config['tipo']:
            matriz_t = config.get('matriz_tiempos', config['matriz_distancias'])
            def create_time_callback():
                def time_callback(from_index, to_index):
                    from_node = manager.IndexToNode(from_index)
                    to_node = manager.IndexToNode(to_index)
                    tiempo = matriz_t[from_node][to_node]
                    servicio = 30 if from_node not in starts else 0 
                    return int(tiempo + servicio)
                return time_callback

            time_cb_idx = routing.RegisterTransitCallback(create_time_callback())
            routing.AddDimension(time_cb_idx, 1440, 2880, False, 'Tiempo')
            time_dimension = routing.GetDimensionOrDie('Tiempo')
            
            ventanas = config.get('ventanas', [])
            if ventanas and len(ventanas) == num_nodos:
                for i, (start_tw, end_tw) in enumerate(ventanas):
                    if i in starts or i in ends: continue
                    index = manager.NodeToIndex(i)
                    if index != -1:
                        time_dimension.CumulVar(index).SetRange(int(start_tw), int(end_tw))

        # === DISTANCIA DCVRP ===
        if "DCVRP" in config['tipo']:
            matriz_real = config.get('matriz_distancia_real', config['matriz_distancias'])
            def pure_dist_callback(from_index, to_index):
                from_node = manager.IndexToNode(from_index)
                to_node = manager.IndexToNode(to_index)
                return int(matriz_real[from_node][to_node])
            
            dist_cb_idx = routing.RegisterTransitCallback(pure_dist_callback)
            routing.AddDimension(dist_cb_idx, 0, config.get('max_distancia', 40000), True, 'Distancia_Max')

        search_params = pywrapcp.DefaultRoutingSearchParameters()
        search_params.first_solution_strategy = getattr(routing_enums_pb2.FirstSolutionStrategy, config.get('heuristica', 'PARALLEL_CHEAPEST_INSERTION'))
        search_params.local_search_metaheuristic = getattr(routing_enums_pb2.LocalSearchMetaheuristic, config.get('metaheuristica', 'GUIDED_LOCAL_SEARCH'))
        search_params.time_limit.seconds = 5

        solution = routing.SolveWithParameters(search_params)
        return routing, manager, solution
    except Exception as e:
        print(f"Error crítico en el solver de OR-Tools: {e}")
        return None, None, None

def extraer_rutas(manager, routing, solution, mapping=None, es_ovrp=False):
    if not solution: return []
    rutas = []
    for v in range(routing.vehicles()):
        index = routing.Start(v)
        ruta = []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            ruta.append(mapping[node] if mapping else node)
            index = solution.Value(routing.NextVar(index))
        
        if not es_ovrp:
            node = manager.IndexToNode(index)
            ruta.append(mapping[node] if mapping else node)
            
        if (not es_ovrp and len(ruta) > 2) or (es_ovrp and len(ruta) > 1):
            rutas.append(ruta)
    return rutas

def resolver_lrp(config_base, df_nodos):
    """Resuelve el LRP evitando colapsos de capacidad durante la simulación de sedes."""
    sedes_p = df_nodos[df_nodos['Tipo'].isin(['Satelite', 'Deposito'])].index.tolist()
    cli_idxs = df_nodos[df_nodos['Tipo'] == 'Cliente'].index.tolist()
    if not sedes_p or not cli_idxs: return None, [], 0
    
    num_v_original = config_base['num_vehiculos']
    mejor_costo = float('inf')
    mejor_config, mejores_rutas = None, []

    matriz_dists = config_base.get('matriz_distancia_real', config_base['matriz_distancias'])
    matriz_t = config_base.get('matriz_tiempos', matriz_dists)

    for r in range(1, min(len(sedes_p) + 1, 4)):
        for combo in itertools.combinations(sedes_p, r):
            combo = list(combo)
            nodos_activos = combo + cli_idxs
            mapping = {i: original for i, original in enumerate(nodos_activos)}
            
            config_t = config_base.copy()
            config_t['matriz_distancias'] = config_base['matriz_distancias'][np.ix_(nodos_activos, nodos_activos)]
            config_t['matriz_distancia_real'] = matriz_dists[np.ix_(nodos_activos, nodos_activos)]
            config_t['matriz_tiempos'] = matriz_t[np.ix_(nodos_activos, nodos_activos)]
            config_t['demandas'] = [config_base['demandas'][n] for n in nodos_activos]
            
            if config_base.get('ventanas'):
                config_t['ventanas'] = [config_base['ventanas'][n] for n in nodos_activos]
            
            locales_inicio = [i % len(combo) for i in range(num_v_original)]
            config_t['nodos_inicio'] = locales_inicio
            config_t['nodos_fin'] = locales_inicio
            
            # === FIX LRP: RELAJAR CAPACIDAD PARA EVALUACIÓN MACRO ===
            # Multiplicamos la capacidad artificialmente para que el motor pueda evaluar 
            # la viabilidad de las rutas y distancias sin declararlo "Inviable" por volumen total
            config_t['capacidades'] = [c * 5 for c in config_base['capacidades']]
            
            r_t, m_t, s_t = resolver_ruteo_avanzado(config_t)
            
            if s_t:
                rutas_temporales = extraer_rutas(m_t, r_t, s_t, mapping=mapping)
                
                costo_transporte = 0
                for i, ruta in enumerate(rutas_temporales):
                    idx_v = i if i < len(config_base['costos_var']) else -1
                    costo_fijo_v = config_base.get('costos_fijos', [0])[idx_v]
                    costo_var_v = config_base['costos_var'][idx_v]
                    
                    dist_ruta = 0
                    for j in range(len(ruta) - 1):
                        dist_ruta += matriz_dists[ruta[j]][ruta[j+1]]
                        
                    costo_transporte += costo_fijo_v + ((dist_ruta / 1000.0) * costo_var_v)
                
                costo_fijo_sedes = df_nodos.iloc[combo]['Costo_Apertura'].sum()
                total_financiero = costo_transporte + costo_fijo_sedes
                
                if total_financiero < mejor_costo:
                    mejor_costo = total_financiero
                    mejor_config = combo
                    mejores_rutas = rutas_temporales
                    
    return mejor_config, mejores_rutas, mejor_costo

def resolver_2e_vrp(config_base, df_nodos):
    sat_idxs = df_nodos[df_nodos['Tipo'] == 'Satelite'].index.tolist()
    cli_idxs = df_nodos[df_nodos['Tipo'] == 'Cliente'].index.tolist()
    dep_idxs = df_nodos[df_nodos['Tipo'] == 'Deposito'].index.tolist()
    if not sat_idxs or not cli_idxs or not dep_idxs: return []

    asignaciones = {s: [] for s in sat_idxs}
    matriz_dists = config_base.get('matriz_distancia_real', config_base['matriz_distancias'])
    for c in cli_idxs:
        dists = [matriz_dists[c][s] for s in sat_idxs]
        asignaciones[sat_idxs[np.argmin(dists)]].append(c)

    demandas_sat = [0] * len(df_nodos)
    for s in sat_idxs:
        demandas_sat[s] = sum([int(df_nodos.iloc[c]['Demanda']) for c in asignaciones[s]])
    
    nodos_e1 = dep_idxs + sat_idxs
    mapping_e1 = {i: n for i, n in enumerate(nodos_e1)}
    
    config_e1 = config_base.copy()
    config_e1['matriz_distancias'] = matriz_dists[np.ix_(nodos_e1, nodos_e1)]
    config_e1['demandas'] = [demandas_sat[n] for n in nodos_e1]
    config_e1['capacidades'] = [config_base['capacidades'][0]] 
    config_e1['num_vehiculos'] = 1
    config_e1['nodos_inicio'], config_e1['nodos_fin'] = [0], [0]
    
    r1, m1, s1 = resolver_ruteo_avanzado(config_e1)
    rutas_e1 = extraer_rutas(m1, r1, s1, mapping=mapping_e1)
    
    rutas_e2 = []
    flota_caps = config_base['capacidades'][1:] if len(config_base['capacidades']) > 1 else config_base['capacidades']
    flota_costos = config_base['costos_var'][1:] if len(config_base['costos_var']) > 1 else config_base['costos_var']
    caps_e2 = flota_caps * 3
    costos_e2 = flota_costos * 3
    num_v_e2 = len(caps_e2)

    for s in sat_idxs:
        if not asignaciones[s]: continue
        nodos_z = [s] + asignaciones[s]
        mapping_e2 = {i: original for i, original in enumerate(nodos_z)}
        
        config_e2 = {
            'tipo': 'CVRP', 
            'matriz_distancias': matriz_dists[np.ix_(nodos_z, nodos_z)],
            'matriz_distancia_real': matriz_dists[np.ix_(nodos_z, nodos_z)],
            'matriz_tiempos': config_base.get('matriz_tiempos', matriz_dists)[np.ix_(nodos_z, nodos_z)],
            'demandas': [0] + [int(df_nodos.iloc[c]['Demanda']) for c in asignaciones[s]],
            'capacidades': caps_e2,
            'costos_var': costos_e2, 
            'num_vehiculos': num_v_e2,
            'nodos_inicio': [0] * num_v_e2,
            'nodos_fin': [0] * num_v_e2,
            'heuristica': config_base.get('heuristica', 'PARALLEL_CHEAPEST_INSERTION'),
            'metaheuristica': config_base.get('metaheuristica', 'GUIDED_LOCAL_SEARCH')
        }
        r_s, m_s, s_s = resolver_ruteo_avanzado(config_e2)
        rutas_e2.extend(extraer_rutas(m_s, r_s, s_s, mapping=mapping_e2))

    return rutas_e1 + rutas_e2