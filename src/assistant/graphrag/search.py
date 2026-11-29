"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from collections.abc import Iterable
from itertools import combinations, pairwise

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

_NOT_FOUND = "В базе знаний не найдено."
_FACT_LIMIT = 8000


def _documents(sources: Iterable[str]) -> list[str]:
    return sorted({source.split("#", 1)[0] for source in sources})


def _answered(text: str, sources: list[str], facts: list[str]) -> Answer:
    text = text.strip()
    if not text or "в базе знаний не найдено" in text.casefold():
        return Answer(_NOT_FOUND, refused=True)
    return Answer(text, sources=sources, facts=facts)


def _unsupported_codes(text: str, question: str, facts: list[str]) -> set[str]:
    grounded = set(find_codes(question))
    for fact in facts:
        grounded.update(find_codes(fact))
    return set(find_codes(text)) - grounded


def _part_fallback(question: str, graph: nx.DiGraph, edges: list[tuple[str, str]]) -> str | None:
    lowered = question.casefold()
    if not any(phrase in lowered for phrase in ("заказать", "заказ", "установить", "какую деталь", "какая деталь")):
        return None

    model_anchors = {f"Model:{code}" for code in find_codes(question) if code_type(code) == "Model"}
    error_anchors = {f"ErrorCode:{code}" for code in find_codes(question) if code_type(code) == "ErrorCode"}
    indicated_components = {
        target
        for source, target in edges
        if source in error_anchors and graph.edges[source, target]["type"] == "INDICATES"
    }
    parts = {
        target
        for source, target in edges
        if graph.edges[source, target]["type"] == "HAS_PART" and (not model_anchors or source in model_anchors)
    }
    if indicated_components:
        parts = {
            part
            for part in parts
            if any(
                graph.has_edge(part, component) and graph.edges[part, component]["type"] == "IS_A"
                for component in indicated_components
            )
        }

    terminal_parts = set()
    for part in parts:
        current = part
        visited = set()
        while current not in visited:
            visited.add(current)
            replacements = [
                target for _, target, attrs in graph.out_edges(current, data=True) if attrs["type"] == "REPLACED_BY"
            ]
            if len(replacements) != 1:
                break
            current = replacements[0]
        terminal_parts.add(current)
    if len(terminal_parts) != 1:
        return None
    part_name = graph.nodes[next(iter(terminal_parts))].get("name")
    return f"Закажите {part_name}." if part_name else None


def _local_edges(graph: nx.DiGraph, anchors: set[str]) -> list[tuple[str, str]]:
    undirected = graph.to_undirected(as_view=True)
    pairs = set()
    if len(anchors) == 1:
        (anchor,) = anchors
        distances = nx.single_source_shortest_path_length(undirected, anchor, cutoff=2)
        for node, distance in distances.items():
            if distance < 2:
                pairs.update((node, neighbor) for neighbor in undirected[node])
    else:
        for source, target in combinations(sorted(anchors), 2):
            for path in nx.all_simple_paths(undirected, source, target, cutoff=3):
                pairs.update(pairwise(path))

    edges = {
        (a, b) for source, target in pairs for a, b in ((source, target), (target, source)) if graph.has_edge(a, b)
    }
    replacements = {edge for edge in edges if graph.edges[edge]["type"] == "REPLACED_BY"}
    if len(anchors) > 1:
        pending = {node for edge in edges for node in edge if node.startswith("Part:")}
        visited = set()
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            for _, target, attrs in graph.out_edges(node, data=True):
                if attrs["type"] == "REPLACED_BY":
                    replacements.add((node, target))
                    pending.add(target)
        terminals = {
            target
            for _, target in replacements
            if not any(attrs["type"] == "REPLACED_BY" for _, _, attrs in graph.out_edges(target, data=True))
        }
        for terminal in terminals:
            edges.update(graph.out_edges(terminal))
    return sorted(replacements) + sorted(edges - replacements)


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники
    graph = kb.graph
    anchors = {f"{code_type(code)}:{code}" for code in find_codes(question)}
    if any(node not in graph for node in anchors):
        return Answer(_NOT_FOUND, refused=True)
    anchors.update(f"{kind}:{name}" for kind, name in find_names(question, kb.vocabulary) if f"{kind}:{name}" in graph)
    if not anchors:
        return Answer(_NOT_FOUND, refused=True)

    facts = []
    sources = set()
    remaining = _FACT_LIMIT
    edges = _local_edges(graph, anchors)
    for source, target in edges:
        attrs = graph.edges[source, target]
        left = source.split(":", 1)[-1]
        right = target.split(":", 1)[-1]
        fact = f"{left} -{attrs['type']}-> {right}"
        line = f"{len(facts) + 1}. {fact}"
        if len(line) + bool(facts) > remaining:
            break
        remaining -= len(line) + bool(facts)
        facts.append(fact)
        sources.update(attrs.get("sources", ()))
    if not facts:
        return Answer(_NOT_FOUND, refused=True)

    context = "\n".join(f"{index}. {fact}" for index, fact in enumerate(facts, 1))
    response = llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "Ты ассистент сервисной службы. Отвечай только по указанным фактам и сохраняй коды дословно. "
                    "Стрелка REPLACED_BY идёт от старой детали к новой. Проследи всю цепочку и для заказа "
                    "или установки назови последнюю применимую деталь. Связь FIXED_BY направлена от кода ошибки "
                    "к регламенту, который устраняет эту ошибку; если такая связь есть и спрашивают регламент, "
                    "назови его. Сразу дай краткий ответ обычным текстом, без пересказа списка рёбер. "
                    "Если сведений для ответа нет, напиши «в базе знаний не найдено»."
                ),
            },
            {"role": "user", "content": f"Факты:\n{context}\n\nВопрос: {question}"},
        ]
    )
    text = response.content
    if _unsupported_codes(text, question, facts):
        text = _part_fallback(question, graph, edges) or _NOT_FOUND
    return _answered(text, _documents(sources), facts)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    # TODO: частичные ответы по сводкам, объединение
    partials = []
    nodes = set()
    for community in kb.communities:
        response = llm.chat(
            [
                {
                    "role": "user",
                    "content": (
                        "Ответь на вопрос только по этой сводке. Верни JSON с текстом answer и целой "
                        "оценкой полезности score от 0 до 10. Если сводка ничего не даёт для ответа "
                        "или относится к другой линейке, верни пустой answer и score 0. Частоты из "
                        "сводки передавай с их компонентом, моделью или линейкой.\n\n"
                        f"Сводка:\n{community.summary}\n\nВопрос: {question}"
                    ),
                }
            ],
            json_schema=MAP_SCHEMA,
        )
        try:
            partial = json.loads(response.content)
        except ValueError:
            continue
        if not isinstance(partial, dict):
            continue
        text, score = partial.get("answer"), partial.get("score")
        if type(score) is int and 0 < score <= 10 and isinstance(text, str) and text.strip():
            partials.append(text.strip())
            nodes.update(community.nodes)

    if not partials:
        return Answer(_NOT_FOUND, refused=True)

    context = "\n".join(f"{index}. {text}" for index, text in enumerate(partials, 1))
    response = llm.chat(
        [
            {
                "role": "user",
                "content": (
                    "Объедини частичные ответы в один ответ на вопрос. Используй только факты, которые "
                    "относятся к запрошенным сущностям или линейке. Сохраняй коды и значения, не переноси "
                    "частоты между моделями и компонентами. Если ответа нет, напиши «в базе знаний не найдено».\n\n"
                    f"Частичные ответы:\n{context}\n\nВопрос: {question}"
                ),
            }
        ]
    )
    sources = {source for node in nodes if node in kb.graph for source in kb.graph.nodes[node].get("sources", ())}
    for start, end, attrs in kb.graph.edges(data=True):
        if start in nodes or end in nodes:
            sources.update(attrs.get("sources", ()))
    return _answered(response.content, _documents(sources), partials)
