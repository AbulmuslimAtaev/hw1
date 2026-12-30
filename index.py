"""Построение локального индекса. Тяжёлые зависимости нужны только при пересчёте."""
import gzip
import hashlib
import json
import re

from config import (CHUNK_SIZE, DATA, METHODS, MODEL_ID, MODEL_SHA, MODEL_URL,
                    PDF_SHA, REVISION, TOKENIZER_SHA)
from corpus import extract, fetch
from search import make_chunks

META = DATA / "sections.json"
INDEX = DATA / "vectors.json.gz"


def signature(sections, queries):
    # В индекс не попадают gold_ids, тип, ссылка и пояснение к вопросу.
    inputs = [PDF_SHA, MODEL_ID, REVISION, CHUNK_SIZE, sections, queries]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def read_index(queries):
    sections = json.loads(META.read_text(encoding="utf-8"))
    with gzip.open(INDEX, "rt", encoding="utf-8") as f:
        vectors = json.load(f)
    if signature(sections, queries) != vectors["signature"]:
        raise ValueError("Входы изменились. Пересоберите индекс с --rebuild")
    return sections, vectors


class Encoder:
    """E5 на CPU. По одной последовательности за раз, без заполнения до общей длины."""

    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        tokenizer = fetch(MODEL_URL + "/tokenizer.json", "tokenizer.json", TOKENIZER_SHA)
        weights = fetch(MODEL_URL + "/onnx/model_quantized.onnx",
                        "model_quantized.onnx", MODEL_SHA)
        self.tok = Tokenizer.from_file(str(tokenizer))
        self.tok.no_padding()
        self.tok.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.model = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
        self.prefix = self.tok.encode("passage:").ids[:-1]  # <s> + префикс
        self.eos = self.tok.token_to_id("</s>")

    def vector(self, ids):
        import numpy as np
        if not 0 < len(ids) <= 512:
            raise ValueError("Длина входа E5 вне допустимого диапазона")
        batch = np.array([ids], dtype=np.int64)
        inputs = {"input_ids": batch, "attention_mask": np.ones_like(batch),
                  "token_type_ids": np.zeros_like(batch)}
        states = self.model.run(["last_hidden_state"], inputs)[0][0]
        vector = states.mean(axis=0)  # Без padding, поэтому усредняем все токены.
        return (vector / np.linalg.norm(vector)).tolist()

    def question(self, text):
        return self.vector(self.tok.encode("query: " + text).ids)

    def passage(self, ids):
        return self.vector(self.prefix + ids + [self.eos])


def prepare_sections(corpus, tokenizer):
    """Формируем единый поток и параллельную карту разделов с номерами страниц."""
    sections, tokens = [], []
    known = {s["section_id"] for s in corpus}
    for node in corpus:
        data = node.copy()
        body = data.pop("text")
        text = f"{data['section_id']}. {data['title']}\n{body}"
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        data["tokens"] = len(ids)
        data["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        # Эти ссылки нужны для аудита разметки. Поиск о них ничего не знает.
        targets = re.findall(r"(?:подраздел|раздел|глав)[а-я]*\s+(\d+(?:\.\d+)*)\b", body, re.I)
        data["references"] = list(dict.fromkeys(t for t in targets if t in known))
        sections.append(data)
        tokens.extend(ids)
    return sections, tokens


def build_index(queries):
    """Единственный вход с вопросами — словарь id -> текст. Сравнения с эталоном ещё нет."""
    corpus = extract()
    model = Encoder()
    sections, tokens = prepare_sections(corpus, model.tok)
    vectors = {"signature": signature(sections, queries)}
    for method in METHODS:
        chunks = make_chunks(sections, method)
        print(f"Индексация {method}, чанков {len(chunks)}", flush=True)
        vectors[method] = [model.passage(tokens[c.start:c.end]) for c in chunks]
    vectors["queries"] = {key: model.question(q) for key, q in queries.items()}

    # Сохраняются векторы, а не готовые ответы. Для воспроизведения поиска хватит Python.
    raw = json.dumps(vectors, separators=(",", ":"), allow_nan=False).encode()
    META.write_text(json.dumps(sections, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    INDEX.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
    return sections, vectors
