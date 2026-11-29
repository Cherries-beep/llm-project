"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен
    graph = nx.DiGraph()
    edge_sources: dict[tuple[str, str, str], set[str]] = {}

    for result in results:
        source = result.chunk_id
        for entity in result.entities:
            node_id = entity.node_id
            if node_id not in graph:
                graph.add_node(node_id, type=entity.type, name=entity.name, sources=set())
            graph.nodes[node_id]["sources"].add(source)

        for relation in result.relations:
            if not relation.matches_schema():
                continue
            subject, obj = relation.subject, relation.object
            for entity in (subject, obj):
                if entity.node_id not in graph:
                    graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=set())
                graph.nodes[entity.node_id]["sources"].add(source)
            key = (subject.node_id, relation.type, obj.node_id)
            edge_sources.setdefault(key, set()).add(source)

    for (subject, relation_type, obj), sources in edge_sources.items():
        graph.add_edge(subject, obj, type=relation_type, weight=len(sources), sources=sources)

    conflicts = 0
    handled: set[tuple[str, str]] = set()
    for subject, obj, attrs in list(graph.edges(data=True)):
        if attrs["type"] != "REPLACED_BY" or subject == obj or (subject, obj) in handled:
            continue
        reverse = graph.get_edge_data(obj, subject)
        if reverse is None or reverse["type"] != "REPLACED_BY":
            continue
        conflicts += 1
        handled.update(((subject, obj), (obj, subject)))
        if attrs["weight"] > reverse["weight"]:
            graph.remove_edge(obj, subject)
        elif attrs["weight"] < reverse["weight"]:
            graph.remove_edge(subject, obj)
        else:
            graph.remove_edge(subject, obj)
            graph.remove_edge(obj, subject)

    graph.graph["conflicts"] = conflicts
    for _, attrs in graph.nodes(data=True):
        attrs["sources"] = sorted(attrs["sources"])
    for _, _, attrs in graph.edges(data=True):
        attrs["sources"] = sorted(attrs["sources"])
    return graph
