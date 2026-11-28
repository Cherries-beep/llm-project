"""Извлечение сущностей и связей из чанка. Требование FR-1."""

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import EXTRACTION_SCHEMA, Chunk, Entity, ExtractionResult, Relation
import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import canonical_name, find_codes, find_names, normalize_code


def _parse_response(content: str) -> dict:
    data = json.loads(content)
    entities, relations = data.get("entities"), data.get("relations")
    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("type"), str)
        or not isinstance(item.get("name"), str)
        for item in entities
    ):
        raise ValueError("Некорректная сущность")
    keys = ("subject_type", "subject", "type", "object_type", "object")
    if any(not isinstance(item, dict) or any(not isinstance(item.get(key), str) for key in keys) for item in relations):
        raise ValueError("Некорректная связь")
    return data


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    empty = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    prompt = (
        "Извлеки только сущности и явно указанные связи из текста. Верни JSON по заданной схеме. "
        "Для каждой связи укажи направление: subject — источник стрелки, object — её конец. "
        "Типы концов должны соответствовать типу связи. Не включай имена документов и коды, которых нет в тексте.\n"
        "Пример: если модель AR-210 входит в линейку Арктика, верни сущности "
        "Model/AR-210 и ProductLine/Арктика и связь "
        "{subject_type: Model, subject: AR-210, type: BELONGS_TO, "
        "object_type: ProductLine, object: Арктика}.\n\n"
        f"Текст чанка ({chunk.chunk_id}):\n{chunk.text}"
    )
    data = None
    for attempt in range(2):
        try:
            messages = [{"role": "user", "content": prompt}]
            if attempt:
                messages.append(
                    {
                        "role": "user",
                        "content": "Предыдущий ответ не соответствовал схеме. Верни корректный JSON-объект.",
                    }
                )
            data = _parse_response(llm.chat(messages, json_schema=EXTRACTION_SCHEMA).content)
            break
        except Exception:
            data = None
    if data is None:
        return empty

    words = vocabulary()
    present_codes = set(find_codes(chunk.text))
    present_names = set(find_names(chunk.text, words))
    entities_by_id: dict[str, Entity] = {}
    dropped = 0

    def grounded_entity(kind: str, name: str) -> Entity | None:
        canonical = canonical_name(kind, name, words)
        if canonical is None:
            return None
        if kind in {"Model", "Part", "ErrorCode", "Procedure"}:
            if normalize_code(name) not in present_codes:
                return None
        elif (kind, canonical) not in present_names:
            return None
        return Entity(kind, canonical)

    for raw in data["entities"]:
        kind, name = raw["type"], raw["name"]
        entity = grounded_entity(kind, name)
        if entity is None:
            dropped += 1
            continue
        entities_by_id[entity.node_id] = entity

    relations: dict[tuple[str, str, str], Relation] = {}
    for raw in data["relations"]:
        subject = grounded_entity(raw["subject_type"], raw["subject"])
        obj = grounded_entity(raw["object_type"], raw["object"])
        relation = Relation(subject, raw["type"], obj) if subject and obj else None
        if (
            relation is None
            or not relation.matches_schema()
        ):
            dropped += 1
            continue
        entities_by_id.setdefault(subject.node_id, subject)
        entities_by_id.setdefault(obj.node_id, obj)
        relations[(subject.node_id, relation.type, obj.node_id)] = relation

    return ExtractionResult(
        chunk.chunk_id,
        chunk.doc_id,
        list(entities_by_id.values()),
        list(relations.values()),
        dropped,
    )
