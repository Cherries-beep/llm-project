"""Сообщества графа и их сводки. Требование FR-3."""

import re
from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

_FREQUENCY_CLAIM = re.compile(
    r"\b(?:чаще|реже|частот\w*|вес\w*|лидер\w*|максим\w*|миним\w*|сумм\w*|статистик\w*|отказ\w*)\b"
    r"|(?<![\w-])\d+(?![\w-])",
    re.IGNORECASE,
)


def _assemble_summary(content: str, failure_facts: list[str]) -> str:
    verified = []
    remaining = 150
    for fact in failure_facts:
        size = len(fact.split())
        if size <= remaining:
            verified.append(fact)
            remaining -= size

    prose = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", content.strip()):
        if not sentence or _FREQUENCY_CLAIM.search(sentence):
            continue
        size = len(sentence.split())
        if size <= remaining:
            prose.append(sentence)
            remaining -= size
    return " ".join(prose + verified)


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку
    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for source, target, attrs in sorted(graph.edges(data=True)):
        weight = attrs.get("weight", 1)
        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)
    if undirected.number_of_edges() == 0:
        groups = [[node] for node in undirected]
    else:
        groups = [sorted(group) for group in nx.community.louvain_communities(undirected, weight="weight", seed=7)]
    return [Community(number, nodes) for number, nodes in enumerate(sorted(groups))]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    # TODO: собрать факты и подсчёты сообщества, попросить модель написать сводку
    members = set(community.nodes)
    facts = []
    failures_by_model: Counter[tuple[str, str]] = Counter()
    for source, target, attrs in sorted(graph.edges(data=True)):
        if source not in members and target not in members:
            continue
        relation_type = attrs["type"]
        weight = attrs.get("weight", 1)
        if relation_type == "FAILED":
            if source in members:
                failures_by_model[(source, target)] += weight
        else:
            measure = (
                "фрагментов, подтверждающих связь кода с компонентом" if relation_type == "INDICATES" else "вес связи"
            )
            facts.append(f"{source} —{relation_type}→ {target} ({measure}: {weight}).")

    failures_by_component: Counter[str] = Counter()
    failures_by_line: Counter[tuple[str, str]] = Counter()
    model_totals: Counter[str] = Counter()
    for (model, component), count in failures_by_model.items():
        failures_by_component[component] += count
        model_totals[model] += count
        for _, line, attrs in graph.out_edges(model, data=True):
            if attrs["type"] == "BELONGS_TO":
                failures_by_line[(line, component)] += count
    entity_list = ", ".join(sorted(members)) or "нет"
    relation_list = "\n".join(facts) or "нет"
    failure_facts = []
    if model_totals:
        maximum = max(model_totals.values())
        leaders = ", ".join(sorted(model for model, count in model_totals.items() if count == maximum))
        failure_facts.append(f"Максимальная сумма весов FAILED — {maximum} у каждой из моделей: {leaders}.")
        component_counts = ", ".join(
            f"{component} — {count}" for component, count in failures_by_component.most_common()
        )
        failure_facts.append(f"Вес FAILED по компонентам, только модели сообщества: {component_counts}.")
        for line in sorted({line for line, _ in failures_by_line}):
            line_counts = ", ".join(
                f"{component} — {count}"
                for (product_line, component), count in sorted(failures_by_line.items(), key=lambda item: -item[1])
                if product_line == line
            )
            failure_facts.append(f"{line}, только модели сообщества: {line_counts}.")
    else:
        failure_facts.append("Данных о частотах отказов нет.")
    failure_details = "\n".join(failure_facts)
    prompt = (
        "Составь связную сводку сообщества не более чем из 150 слов. Опиши, какие сущности входят "
        "в сообщество и как они связаны. Сохраняй направление замен: стрелка идёт от старой детали "
        "к новой, общий поставщик не связывает цепочки замен. Отличай участников сообщества от внешних "
        "узлов. Пиши связный текст без собственных подсчётов, сравнений частот и числовых утверждений. "
        "Итоги по отказам код добавит к твоему тексту. Вес FAILED считает фрагменты с извлечённым отказом. "
        "Вес INDICATES считает фрагменты, подтверждающие связь кода с компонентом.\n\n"
        f"Сущности сообщества:\n{entity_list}\n\n"
        f"Связи и их веса:\n{relation_list}\n\n"
        f"Готовые утверждения о FAILED:\n{failure_details}"
    )
    response = llm.chat([{"role": "user", "content": prompt}])
    return _assemble_summary(response.content, failure_facts)
