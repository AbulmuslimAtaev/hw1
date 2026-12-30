"""Поиск по чанкам и ранжирование разделов."""
from dataclasses import dataclass

CHUNK_SIZE = 200
PARENT_PENALTY = 0.05
METHODS = ("baseline", "structure-aware")


@dataclass
class Chunk:
    """Интервал [start, end) и число токенов из каждого раздела."""
    chunk_id: str
    start: int
    end: int
    parts: dict[str, int]


def make_chunks(sections, method, size=CHUNK_SIZE):
    """Окно baseline может пересечь границу раздела. Окно structure-aware заканчивается на ней."""
    if method not in METHODS or size <= 0:
        raise ValueError("Неизвестный метод или неверный размер чанка")
    bounds = []
    total = 0
    for section in sections:
        end = total + section["tokens"]
        bounds.append((total, end, section["section_id"]))
        total = end

    if method == "baseline":
        ranges = [(0, total)]
        prefix = "B"
    else:
        ranges = [(a, b) for a, b, _ in bounds]
        prefix = "S"

    chunks = []
    for left, right in ranges:
        for start in range(left, right, size):
            end = min(start + size, right)
            parts = {
                sid: min(end, b) - max(start, a)
                for a, b, sid in bounds if a < end and b > start
            }
            chunks.append(Chunk(f"{prefix}{len(chunks) + 1:04d}", start, end, parts))
    return chunks


def aggregate(sections, chunks, scores, method, penalty=PARENT_PENALTY):
    """Берём максимум по чанкам. В structure-aware учитываем ещё и оценки потомков."""
    if len(chunks) != len(scores) or method not in METHODS:
        raise ValueError("Некорректные данные для агрегации")
    own = {}
    for chunk, score in zip(chunks, scores):
        for sid, length in chunk.parts.items():
            # Если чанк общий, его балл получают все разделы из parts.
            if sid not in own or (score, length) > own[sid][:2]:
                own[sid] = (score, length, chunk.chunk_id)

    ids = [s["section_id"] for s in sections]
    values = {sid: own[sid][0] for sid in ids}
    origin = {sid: sid for sid in ids}
    if method == "structure-aware":
        # Обходим оглавление с конца, чтобы учесть всех потомков до обработки родителя.
        for s in reversed(sections):
            child, parent = s["section_id"], s["parent_id"]
            if parent and values[child] - penalty > values[parent]:
                values[parent] = values[child] - penalty
                origin[parent] = origin[child]

    # При равных баллах сравниваем число своих токенов в лучшем чанке.
    # Если совпало и оно, sorted сохранит порядок оглавления.
    ordered = sorted(ids, key=lambda sid: (-values[sid], -own[sid][1]))
    return [
        {"section_id": sid, "score": round(values[sid], 8),
         "own_score": round(own[sid][0], 8), "source_id": origin[sid],
         "chunk_id": own[origin[sid]][2]}
        for sid in ordered
    ]


def search(sections, chunks, vectors, query_vector, method):
    """После нормировки скалярное произведение равно косинусному сходству."""
    scores = [sum(a * b for a, b in zip(query_vector, vec, strict=True)) for vec in vectors]
    return aggregate(sections, chunks, scores, method)


def predict(sections, vectors, queries):
    chunks = {m: make_chunks(sections, m) for m in METHODS}
    found = {}
    for qid, query_vec in queries.items():
        found[qid] = {
            m: search(sections, chunks[m], vectors[m], query_vec, m)[:10]
            for m in METHODS
        }
    return chunks, found
