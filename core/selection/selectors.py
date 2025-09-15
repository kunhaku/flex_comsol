def select_edges_by_type(gp, edge_type: str):
    return [ (e[0], e[1]) for e in gp.get_edges()
             if len(e)>2 and isinstance(e[2], dict) and e[2].get("type")==edge_type ]
