"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re

from assistant.infra.config import vocabulary
from assistant.infra.grounding import canonical_name, code_type, find_codes, find_names, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import EXTRACTION_SCHEMA, Chunk, Entity, ExtractionResult, Relation


def _parse_response(content: str) -> dict:
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("Ожидался JSON-объект")
    entities, relations = data.get("entities"), data.get("relations")
    if not isinstance(entities, list) or not isinstance(relations, list):
        raise ValueError("Ожидались списки сущностей и связей")
    if any(
        not isinstance(item, dict) or not isinstance(item.get("type"), str) or not isinstance(item.get("name"), str)
        for item in entities
    ):
        raise ValueError("Некорректная сущность")
    keys = ("subject_type", "subject", "type", "object_type", "object")
    if any(not isinstance(item, dict) or any(not isinstance(item.get(key), str) for key in keys) for item in relations):
        raise ValueError("Некорректная связь")
    return data


def _explicit_relations(text: str, words: dict[str, list[str]]) -> list[Relation]:
    relations = []

    def only_code(fragment: str, kind: str) -> Entity | None:
        codes = [code for code in find_codes(fragment) if code_type(code) == kind]
        return Entity(kind, codes[0]) if len(codes) == 1 else None

    composition = re.search(r"^В\s+([^\s]+) установлены следующие узлы\.", text, re.MULTILINE)
    if composition:
        model = only_code(composition[1], "Model")
        if model:
            for row in re.finditer(
                r"^-\s+(.+?)\s+[–-]\s+деталь\s+(P-\d{4}[A-Z]?)\s*,\s*поставщик\s+[«\"]?([^»\"\n]+)[»\"]?\s*$",
                text,
                re.MULTILINE | re.IGNORECASE,
            ):
                component_name = next(
                    (name for name in words.get("Component", []) if name.casefold() == row[1].casefold()),
                    None,
                )
                component = Entity("Component", component_name) if component_name else None
                part = only_code(row[2], "Part")
                supplier_name = next(
                    (name for name in words.get("Supplier", []) if name.casefold() == row[3].strip().casefold()),
                    None,
                )
                supplier = Entity("Supplier", supplier_name) if supplier_name else None
                if part:
                    relations.append(Relation(model, "HAS_PART", part))
                    if component:
                        relations.append(Relation(part, "IS_A", component))
                    if supplier:
                        relations.append(Relation(part, "SUPPLIED_BY", supplier))

    equipment = re.search(r"^Оборудование:[^.!?\n]+", text, re.MULTILINE)
    diagnosis = re.search(r"^Диагностика показала отказ узла:\s*([^.!?\n]+)", text, re.MULTILINE)
    if equipment and diagnosis:
        model = only_code(equipment[0], "Model")
        component = diagnosis[1].strip().strip("«»").casefold()
        name = next((name for name in words.get("Component", []) if name.casefold() == component), None)
        if model and name:
            relations.append(Relation(model, "FAILED", Entity("Component", name)))

    replacement = re.search(
        r"^Деталь ([^\n]+?) снята с производства\. Вместо неё устанавливается деталь ([^.!?\n]+)\.",
        text,
        re.MULTILINE,
    )
    orders = re.search(r"^Новые заказы оформляются только на ([^.!?\n]+)\.", text, re.MULTILINE)
    if replacement and orders:
        old = only_code(replacement[1], "Part")
        new = only_code(replacement[2], "Part")
        if old and new and old != new and new == only_code(orders[1], "Part"):
            relations.append(Relation(old, "REPLACED_BY", new))

    procedure = re.search(r"^Регламент ([^\n]+?) применяется при ошибке ([^.!?\n]+)\.", text, re.MULTILINE)
    if procedure:
        regulation = only_code(procedure[1], "Procedure")
        error = only_code(procedure[2], "ErrorCode")
        if regulation and error:
            relations.append(Relation(error, "FIXED_BY", regulation))

    return relations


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
        "Типы сущностей: Model — модель оборудования, Part — конкретный номер детали P-..., "
        "Component — вид узла, ErrorCode — код ошибки, Procedure — регламент, "
        "ProductLine — линейка, Supplier — поставщик.\n"
        "Допустимые направления связей: Model -BELONGS_TO-> ProductLine; Model -HAS_PART-> Part; "
        "Part -IS_A-> Component; ErrorCode -INDICATES-> Component; ErrorCode -FIXED_BY-> Procedure; "
        "Part -REPLACED_BY-> Part; Part -SUPPLIED_BY-> Supplier; Model -FAILED-> Component.\n"
        "Пример замены: P-1042 заменена на P-1042B: "
        "{subject_type: Part, subject: P-1042, type: REPLACED_BY, object_type: Part, object: P-1042B}.\n"
        "Пример отказа: на AR-210 отказало пусковое реле: "
        "{subject_type: Model, subject: AR-210, type: FAILED, object_type: Component, object: пусковое реле}.\n"
        "Пример: если модель AR-210 входит в линейку Арктика, верни сущности "
        "Model/AR-210 и ProductLine/Арктика и связь "
        "{subject_type: Model, subject: AR-210, type: BELONGS_TO, "
        "object_type: ProductLine, object: Арктика}.\n\n"
        f"Текст чанка ({chunk.chunk_id}):\n{chunk.text}"
    )
    options = {}
    if "\n## Состав узлов\n" in chunk.text:
        prompt += (
            "\nВ разделе «Состав узлов» модель названа перед списком установленных узлов. "
            "Для каждой строки «вид узла – деталь P-..., поставщик ...» верни три отдельные связи: "
            "HAS_PART от модели к номеру детали, IS_A от номера детали к виду узла, "
            "SUPPLIED_BY от номера детали к поставщику. Включи все строки. "
            "Сущности, уже указанные в концах связей, в entities можно не дублировать."
        )
        options["max_tokens"] = 4096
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
            data = _parse_response(llm.chat(messages, json_schema=EXTRACTION_SCHEMA, **options).content)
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
        if relation is None or not relation.matches_schema():
            dropped += 1
            continue
        entities_by_id.setdefault(subject.node_id, subject)
        entities_by_id.setdefault(obj.node_id, obj)
        relations[(subject.node_id, relation.type, obj.node_id)] = relation

    for relation in _explicit_relations(chunk.text, words):
        subject, obj = relation.subject, relation.object
        entities_by_id.setdefault(subject.node_id, subject)
        entities_by_id.setdefault(obj.node_id, obj)
        relations.setdefault((subject.node_id, relation.type, obj.node_id), relation)

    return ExtractionResult(
        chunk.chunk_id,
        chunk.doc_id,
        list(entities_by_id.values()),
        list(relations.values()),
        dropped,
    )
