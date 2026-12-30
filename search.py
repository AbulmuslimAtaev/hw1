"""Разбиение, точный плотный поиск и агрегация. Эталонов здесь нет."""
from dataclasses import dataclass

from config import CHUNK_SIZE, METHODS, PARENT_PENALTY


@dataclass
class Chunk:
    chunk_id: str
    start: int             # Включительно, от начала общего потока токенов.
    end: int               # Не включительно.
    parts: dict            # section_id -> число токенов из этого раздела.


def make_chunks(sections, method, size=CHUNK_SIZE):
    """Два способа нарезать один и тот же поток токенов без перекрытия."""
    if method not in METHODS or size <= 0:
        raise ValueError("Неизвестный метод или неверный размер чанка")
    bounds = []
    pos = 0
    for s in sections:
        end = pos + s["tokens"]
        bounds.append((pos, end, s["section_id"]))
        pos = end

    if method == "baseline":
        ranges = [(0, pos)]
        prefix = "B"
    else:
        ranges = [(a, b) for a, b, _ in bounds]
        prefix = "S"

    chunks = []
    for left, right in ranges:
        for start in range(left, right, size):
            end = min(start + size, right)
            parts = {sid: min(end, b) - max(start, a)
                     for a, b, sid in bounds if a < end and b > start}
            chunks.append(Chunk(f"{prefix}{len(chunks)+1:04d}", start, end, parts))
    return chunks


def aggregate(sections, chunks, scores, method, penalty=PARENT_PENALTY):
    """Для каждого раздела берём лучший чанк. По дереву идём от листьев к корням."""
    if len(chunks) != len(scores) or method not in METHODS:
        raise ValueError("Некорректные данные для агрегации")
    own = {}
    for chunk, score in zip(chunks, scores):
        for sid, length in chunk.parts.items():
            # Смешанный чанк даёт оценку каждому пересечённому разделу.
            if sid not in own or (score, length) > own[sid][:2]:
                own[sid] = (score, length, chunk.chunk_id)

    ids = [s["section_id"] for s in sections]
    values = {sid: own[sid][0] for sid in ids}
    origin = {sid: sid for sid in ids}
    if method == "structure-aware":
        # В оглавлении родитель всегда расположен перед потомками.
        for s in reversed(sections):
            child, parent = s["section_id"], s["parent_id"]
            if parent and values[child] - penalty > values[parent]:
                values[parent] = values[child] - penalty
                origin[parent] = origin[child]

    # При равенстве оценок выше раздел с большим вкладом в свой лучший чанк.
    # При полном равенстве стабильная сортировка сохраняет порядок документа.
    ordered = sorted(ids, key=lambda sid: (-values[sid], -own[sid][1]))
    return [
        {"section_id": sid, "score": round(values[sid], 8),
         "own_score": round(own[sid][0], 8), "source_id": origin[sid],
         "chunk_id": own[origin[sid]][2]}
        for sid in ordered
    ]


def search(sections, chunks, vectors, query_vector, method):
    """Векторы E5 заранее нормированы. Их скалярное произведение равно косинусу."""
    scores = [sum(a*b for a, b in zip(query_vector, vec)) for vec in vectors]
    return aggregate(sections, chunks, scores, method)
