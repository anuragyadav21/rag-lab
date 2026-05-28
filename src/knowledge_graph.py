"""
Concept graph built with NetworkX; export to JSON for UI and agents.
"""

from __future__ import annotations

from typing import Any

import networkx as nx


def build_concept_graph_from_concepts(
    concepts: list[str],
    *,
    query: str = "",
) -> nx.DiGraph:
    G = nx.DiGraph()
    concepts = [c.strip() for c in concepts if c and str(c).strip()]
    for c in concepts:
        G.add_node(c, label=c)
    # Light heuristic edges: chain top concepts + query token overlap
    for i in range(len(concepts) - 1):
        G.add_edge(concepts[i], concepts[i + 1], relation="related_to")
    q_terms = [w for w in query.replace("?", " ").split() if len(w) > 3]
    for t in q_terms[:5]:
        for c in concepts[:5]:
            if t.lower() in c.lower() or c.lower() in t.lower():
                G.add_edge(t, c, relation="query_links")
    return G


def graph_to_json(G: nx.DiGraph) -> dict[str, Any]:
    nodes = [{"id": n, "label": G.nodes[n].get("label", n)} for n in G.nodes()]
    edges = [
        {"source": u, "target": v, "relation": data.get("relation", "related")}
        for u, v, data in G.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}
