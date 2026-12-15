"""Neo4j access. All queries are parameterised: user text is never concatenated into Cypher."""
from neo4j import GraphDatabase
from neo4j.graph import Node, Relationship, Path

from . import config


class KG:
    def __init__(self, cfg=None):
        cfg = cfg or config.load()
        self.database = cfg.get("NEO4J_DATABASE") or None
        self.driver = GraphDatabase.driver(cfg["NEO4J_URI"], auth=(cfg["NEO4J_USERNAME"], cfg["NEO4J_PASSWORD"]),
                                           notifications_min_severity="OFF")

    def close(self):
        self.driver.close()

    def run(self, cypher, params=None):
        """Run a read query and return a list of plain dicts (named columns)."""
        with self.driver.session(database=self.database) as s:
            result = s.run(cypher, params or {})
            return [_plain(r.data()) for r in result]

    def run_graph(self, cypher, params=None):
        """Run a query that returns paths/nodes/relationships; return (nodes, edges) for drawing."""
        nodes, edges = {}, {}
        with self.driver.session(database=self.database) as s:
            for record in s.run(cypher, params or {}):
                for value in record.values():
                    _collect(value, nodes, edges)
        return list(nodes.values()), list(edges.values())


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if hasattr(value, "iso_format"):          # neo4j Date / DateTime
        return value.iso_format()
    if isinstance(value, float):
        return round(value, 4)
    return value


NAME_KEYS = {
    "Driver": lambda p: f"{p.get('forename', '')} {p.get('surname', '')}".strip(),
    "Constructor": lambda p: p.get("constructor_name"),
    "Circuit": lambda p: p.get("circuit_name"),
    "Race": lambda p: f"{p.get('year')} {p.get('name')}",
    "Season": lambda p: str(p.get("year")),
    "Status": lambda p: p.get("status"),
    "Result": lambda p: f"Result {p.get('resultId')} (P{p.get('positionText')})",
    "Qualifying": lambda p: f"Qualifying {p.get('qualifyId')} (Q-pos {p.get('position')})",
    "PitStop": lambda p: f"PitStop {p.get('eventId')} ({p.get('duration')} s)",
}


def _node_dict(n):
    label = next(iter(n.labels), "Node")
    props = _plain(dict(n))
    caption = NAME_KEYS.get(label, lambda p: str(p))(props)
    return {"id": n.element_id, "label": label, "caption": caption, "properties": props}


def _collect(value, nodes, edges):
    if isinstance(value, Path):
        for n in value.nodes:
            nodes[n.element_id] = _node_dict(n)
        for r in value.relationships:
            _collect(r, nodes, edges)
    elif isinstance(value, Node):
        nodes[value.element_id] = _node_dict(value)
    elif isinstance(value, Relationship):
        for n in (value.start_node, value.end_node):
            if n is not None and n.element_id not in nodes:
                nodes[n.element_id] = _node_dict(n)
        edges[value.element_id] = {"id": value.element_id, "type": value.type,
                                   "source": value.start_node.element_id, "target": value.end_node.element_id}
    elif isinstance(value, list):
        for v in value:
            _collect(v, nodes, edges)
