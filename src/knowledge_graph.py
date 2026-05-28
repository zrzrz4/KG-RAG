"""Knowledge Graph: Neo4j + NetworkX for entity-relation extraction and graph-augmented retrieval."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from src.config import KnowledgeGraphConfig


# ── Data Models ─────────────────────────────────────────────

@dataclass
class Entity:
    name: str
    entity_type: str = "CONCEPT"
    properties: dict[str, Any] = field(default_factory=dict)
    chunk_ids: list[str] = field(default_factory=list)


@dataclass
class Relation:
    source: str
    target: str
    relation_type: str
    properties: dict[str, Any] = field(default_factory=dict)
    chunk_ids: list[str] = field(default_factory=list)


@dataclass
class KGQueryResult:
    entities: list[Entity]
    relations: list[Relation]
    context_text: str  # human-readable graph context for the LLM


# ── Entity Extractor (LLM-based) ───────────────────────────

class EntityExtractor:
    """Extract entities and relations from text using LLM."""

    def __init__(self, config: KnowledgeGraphConfig, llm_fn=None):
        self.config = config
        self._llm_fn = llm_fn  # callable(prompt) -> str

    def extract(self, text: str, chunk_id: str = "") -> tuple[list[Entity], list[Relation]]:
        """Extract entities and relations from text."""
        if self._llm_fn is None:
            return self._extract_regex(text, chunk_id)
        return self._extract_llm(text, chunk_id)

    def _extract_llm(self, text: str, chunk_id: str) -> tuple[list[Entity], list[Relation]]:
        relation_types = ", ".join(self.config.entity_extraction.relation_types)
        prompt = f"""从以下文本中提取实体和关系。严格返回JSON格式。

关系类型: {relation_types}

文本:
{text[:1000]}

返回格式:
{{"entities": [{{"name": "...", "type": "CONCEPT"}}], "relations": [{{"source": "...", "target": "...", "type": "RELATED_TO"}}]}}

只返回JSON，不要其他文字。"""

        try:
            import re
            response = self._llm_fn(prompt)
            # 提取 JSON（处理 markdown 代码块包裹的情况）
            json_match = re.search(r'\{[\s\S]*\}', response)
            if not json_match:
                raise ValueError(f"No JSON found in response: {response[:100]}")
            data = json.loads(json_match.group())

            entities = [
                Entity(
                    name=e["name"],
                    entity_type=e.get("type", "CONCEPT"),
                    chunk_ids=[chunk_id] if chunk_id else [],
                )
                for e in data.get("entities", [])[: self.config.entity_extraction.max_entities]
            ]
            relations = [
                Relation(
                    source=r["source"],
                    target=r["target"],
                    relation_type=r.get("type", "RELATED_TO"),
                    chunk_ids=[chunk_id] if chunk_id else [],
                )
                for r in data.get("relations", [])
            ]
            return entities, relations
        except Exception as e:
            logger.warning(f"LLM entity extraction failed: {e}")
            return self._extract_regex(text, chunk_id)

    def _extract_regex(self, text: str, chunk_id: str) -> tuple[list[Entity], list[Relation]]:
        """Fallback: simple regex-based entity extraction."""
        import re

        # Extract capitalized phrases as entities
        patterns = [
            (r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+", "CONCEPT"),  # English proper nouns
            (r"[一-鿿]{2,6}(?:技术|算法|框架|模型|系统|方法|理论|原理)", "TECH"),  # Chinese tech terms
            (r"[A-Z]{2,}(?:\.[A-Z]+)*", "ORG"),  # Acronyms
        ]

        entities: list[Entity] = []
        seen: set[str] = set()
        for pattern, etype in patterns:
            for match in re.finditer(pattern, text):
                name = match.group().strip()
                if name not in seen and len(name) > 1:
                    seen.add(name)
                    entities.append(Entity(name=name, entity_type=etype, chunk_ids=[chunk_id] if chunk_id else []))

        return entities[: self.config.entity_extraction.max_entities], []


# ── Knowledge Graph Store ───────────────────────────────────

class KnowledgeGraphStore:
    """Unified KG interface: Neo4j (production) or NetworkX (local)."""

    def __init__(self, config: KnowledgeGraphConfig):
        self.config = config
        self._driver = None
        self._nx_graph = None

    # ── Initialization ──────────────────────────────────────

    def connect(self):
        if self.config.provider == "neo4j":
            self._connect_neo4j()
        else:
            self._init_networkx()

    def close(self):
        if self._driver:
            self._driver.close()

    def _connect_neo4j(self):
        from neo4j import GraphDatabase

        cfg = self.config.neo4j
        self._driver = GraphDatabase.driver(cfg.uri, auth=(cfg.username, cfg.password))
        # Verify connectivity
        self._driver.verify_connectivity()
        logger.info(f"Connected to Neo4j: {cfg.uri}")

        # Create constraints
        with self._driver.session(database=cfg.database) as session:
            session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")

    def _init_networkx(self):
        import networkx as nx
        from pathlib import Path

        graph_path = Path(self.config.networkx.graph_path)
        if graph_path.exists():
            self._nx_graph = nx.read_gml(str(graph_path))
            logger.info(f"Loaded NetworkX graph: {self._nx_graph.number_of_nodes()} nodes")
        else:
            self._nx_graph = nx.DiGraph()
            logger.info("Created new NetworkX graph")

    # ── Write Operations ────────────────────────────────────

    def add_entities(self, entities: list[Entity]):
        if self.config.provider == "neo4j":
            self._add_entities_neo4j(entities)
        else:
            self._add_entities_nx(entities)

    def add_relations(self, relations: list[Relation]):
        if self.config.provider == "neo4j":
            self._add_relations_neo4j(relations)
        else:
            self._add_relations_nx(relations)

    def _add_entities_neo4j(self, entities: list[Entity]):
        with self._driver.session(database=self.config.neo4j.database) as session:
            for entity in entities:
                session.run(
                    """
                    MERGE (e:Entity {name: $name})
                    SET e.type = $type
                    SET e.chunk_ids = coalesce(e.chunk_ids, []) + $chunk_ids
                    """,
                    name=entity.name,
                    type=entity.entity_type,
                    chunk_ids=entity.chunk_ids,
                )

    def _add_relations_neo4j(self, relations: list[Relation]):
        with self._driver.session(database=self.config.neo4j.database) as session:
            for rel in relations:
                session.run(
                    f"""
                    MATCH (a:Entity {{name: $source}})
                    MATCH (b:Entity {{name: $target}})
                    MERGE (a)-[r:{rel.relation_type}]->(b)
                    SET r.chunk_ids = coalesce(r.chunk_ids, []) + $chunk_ids
                    """,
                    source=rel.source,
                    target=rel.target,
                    chunk_ids=rel.chunk_ids,
                )

    def _add_entities_nx(self, entities: list[Entity]):
        for e in entities:
            if self._nx_graph.has_node(e.name):
                existing = self._nx_graph.nodes[e.name]
                existing["chunk_ids"] = list(set(existing.get("chunk_ids", []) + e.chunk_ids))
            else:
                self._nx_graph.add_node(e.name, type=e.entity_type, chunk_ids=e.chunk_ids)

    def _add_relations_nx(self, relations: list[Relation]):
        for r in relations:
            if self._nx_graph.has_edge(r.source, r.target):
                edge = self._nx_graph[r.source][r.target]
                edge["chunk_ids"] = list(set(edge.get("chunk_ids", []) + r.chunk_ids))
            else:
                self._nx_graph.add_edge(
                    r.source, r.target, type=r.relation_type, chunk_ids=r.chunk_ids
                )

    # ── Query Operations ────────────────────────────────────

    def query_entity(self, entity_name: str, hops: int = 2) -> KGQueryResult:
        """Query an entity and its neighborhood up to N hops."""
        if self.config.provider == "neo4j":
            return self._query_neo4j(entity_name, hops)
        return self._query_nx(entity_name, hops)

    def _query_neo4j(self, name: str, hops: int) -> KGQueryResult:
        with self._driver.session(database=self.config.neo4j.database) as session:
            result = session.run(
                """
                MATCH (e:Entity)-[r*1..""" + str(hops) + """]->(neighbor:Entity)
                WHERE e.name CONTAINS $name OR neighbor.name CONTAINS $name
                RETURN e, r, neighbor
                LIMIT 50
                """,
                name=name,
            )

            entities: list[Entity] = []
            relations: list[Relation] = []
            seen_entities: set[str] = set()
            seen_rels: set[str] = set()

            for record in result:
                e = record["e"]
                if e["name"] not in seen_entities:
                    seen_entities.add(e["name"])
                    entities.append(Entity(name=e["name"], entity_type=e.get("type", "CONCEPT")))

                n = record["neighbor"]
                if n["name"] not in seen_entities:
                    seen_entities.add(n["name"])
                    entities.append(Entity(name=n["name"], entity_type=n.get("type", "CONCEPT")))

                for rel in record["r"]:
                    rel_key = f"{rel.start_node['name']}-{rel.type}->{rel.end_node['name']}"
                    if rel_key not in seen_rels:
                        seen_rels.add(rel_key)
                        relations.append(
                            Relation(
                                source=rel.start_node["name"],
                                target=rel.end_node["name"],
                                relation_type=rel.type,
                            )
                        )

        context_text = self._build_context_text(entities, relations)
        return KGQueryResult(entities=entities, relations=relations, context_text=context_text)

    def _query_nx(self, name: str, hops: int) -> KGQueryResult:
        import networkx as nx

        entities: list[Entity] = []
        relations: list[Relation] = []
        matched_nodes: set[str] = set()

        # Find matching nodes
        for node in self._nx_graph.nodes:
            if name.lower() in node.lower():
                matched_nodes.add(node)

        # BFS to get neighbors
        for seed in matched_nodes:
            for target in nx.descendants_at_distance(self._nx_graph, seed, range(1, hops + 1)):
                matched_nodes.add(target)

        for node in matched_nodes:
            ndata = self._nx_graph.nodes[node]
            entities.append(Entity(name=node, entity_type=ndata.get("type", "CONCEPT")))

        for u, v, data in self._nx_graph.edges(data=True):
            if u in matched_nodes and v in matched_nodes:
                relations.append(Relation(source=u, target=v, relation_type=data.get("type", "RELATED_TO")))

        context_text = self._build_context_text(entities, relations)
        return KGQueryResult(entities=entities, relations=relations, context_text=context_text)

    def save(self):
        """Persist graph (NetworkX only)."""
        if self.config.provider == "networkx" and self._nx_graph is not None:
            import networkx as nx
            from pathlib import Path

            path = Path(self.config.networkx.graph_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            nx.write_gml(self._nx_graph, str(path))
            logger.info(f"Saved NetworkX graph: {self._nx_graph.number_of_nodes()} nodes")

    @staticmethod
    def _build_context_text(entities: list[Entity], relations: list[Relation]) -> str:
        """Build human-readable context for LLM augmentation."""
        lines = ["## Knowledge Graph Context\n"]
        if entities:
            lines.append("### Entities:")
            for e in entities[:20]:
                lines.append(f"- {e.name} ({e.entity_type})")
        if relations:
            lines.append("\n### Relations:")
            for r in relations[:20]:
                lines.append(f"- {r.source} --[{r.relation_type}]--> {r.target}")
        return "\n".join(lines)
