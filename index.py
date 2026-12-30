"""Извлечение разделов из PDF и построение индекса E5."""
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import urllib.request
from contextlib import closing
from pathlib import Path

from search import CHUNK_SIZE, METHODS, make_chunks

DATA = Path(__file__).resolve().parent / "data"
CACHE = DATA / ".cache"
META = DATA / "sections.json"
INDEX = DATA / "vectors.json.gz"

PDF_URL = "https://repo.postgrespro.ru/doc/pgsql/17.6/ru/postgres-A4.pdf"
PDF_SHA = "7933302998e178d3f7107d7bb44029f16d81551365a5252fd05d3e06ed9a06ae"
FIRST_PAGE, LAST_PAGE = 76, 158  # В печатной версии это страницы с 48-й по 130-ю.
MODEL_ID = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}"
MODEL_SHA = "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"
TOKENIZER_SHA = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"


def signature(sections, queries):
    inputs = [PDF_SHA, MODEL_ID, REVISION, CHUNK_SIZE, sections, queries]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def read_index(queries):
    sections = json.loads(META.read_text(encoding="utf-8"))
    with gzip.open(INDEX, "rt", encoding="utf-8") as f:
        vectors = json.load(f)
    if queries.keys() != vectors["queries"].keys():
        raise ValueError("ID векторов запросов не соответствуют вопросам")
    if signature(sections, queries) != vectors["signature"]:
        raise ValueError("Индекс устарел. Запустите run.py --rebuild.")
    return sections, vectors


def fetch(url, name, sha256):
    """Проверяем SHA-256 даже у файлов, которые уже есть на диске."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / name
    candidate = path
    if not path.exists():
        candidate = path.with_suffix(".part")
        print(f"Загружаю {name}...", flush=True)
        # curl использует системное хранилище сертификатов на macOS.
        if shutil.which("curl"):
            subprocess.run(["curl", "-L", "--fail", "--silent", "--show-error",
                            "--retry", "2", "--max-time", "180", url, "-o", str(candidate)],
                           check=True)
        else:
            with urllib.request.urlopen(url, timeout=120) as src, candidate.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    with candidate.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != sha256:
        raise ValueError(f"У файла {name} другая контрольная сумма. Проверьте источник {url}")
    if candidate != path:
        candidate.replace(path)
    return path


def normalise(text):
    return " ".join(text.replace("\x02", "").split())


def page_text(doc, page_no):
    """В этом PDF символ 0x02 отмечает перенос слова."""
    with closing(doc[page_no - 1]) as page:
        lines = page.get_textpage().get_text_bounded().splitlines()
    if lines[0].strip() in ("Определение данных", "Модификация данных", "Запросы"):
        lines.pop(0)
    text = " ".join(lines).strip()
    footer = str(page_no - 28)
    if not text.endswith(footer):
        raise ValueError(f"Неожиданный колонтитул, страница {page_no}")
    text = text[:-len(footer)].rstrip()
    # Последнее слово может продолжаться на следующей странице.
    return normalise(text) + ("" if text.endswith("\x02") else " ")


def extract():
    import pypdfium2 as pdf
    path = fetch(PDF_URL, "postgres-A4.pdf", PDF_SHA)
    with pdf.PdfDocument(path) as doc:
        pages = {n: page_text(doc, n) for n in range(FIRST_PAGE, LAST_PAGE + 1)}
        offsets, parts, start = {}, [], 0
        for n, text in pages.items():
            offsets[n] = start
            parts.append(text)
            start += len(text)
        whole = "".join(parts)
        nodes = []
        for mark in doc.get_toc(max_depth=7):
            dest = mark.get_dest()
            if dest is None or dest.get_index() is None:
                continue
            n = dest.get_index() + 1
            if n not in pages:
                continue
            heading = normalise(mark.get_title())
            match = re.fullmatch(r"(?:Глава )?([567](?:\.\d+)*)\. (.+)", heading)
            if not match or pages[n].count(heading) != 1:
                raise ValueError(f"Неоднозначный заголовок на странице {n}: {heading}")
            sid, title = match.groups()
            begin = offsets[n] + pages[n].index(heading)
            nodes.append((begin, n, sid, title, len(heading)))

    sections = []
    for i, (begin, n, sid, title, size) in enumerate(nodes):
        end = nodes[i + 1][0] if i + 1 < len(nodes) else len(whole)
        if end < begin + size:
            raise ValueError("Нарушен порядок заголовков")
        last = max(p for p, off in offsets.items() if off < end)
        # Текст подраздела не дублируем в родительском разделе.
        sections.append(dict(section_id=sid, parent_id=sid.rpartition(".")[0] or None,
                             title=title, first_page=n, last_page=last,
                             text=whole[begin + size:end].strip()))
    if len(sections) != 83 or nodes[0][0] != 0:
        raise ValueError("В выбранных главах ожидается 83 раздела")
    return sections


class Encoder:
    """E5 обрабатывает по одному тексту на CPU."""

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
        self.model = ort.InferenceSession(
            str(weights), options, providers=["CPUExecutionProvider"]
        )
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
        vector = states.mean(axis=0)  # У текста нет токенов-заполнителей.
        return (vector / np.linalg.norm(vector)).tolist()

    def question(self, text):
        return self.vector(self.tok.encode("query: " + text).ids)

    def passage(self, ids):
        return self.vector(self.prefix + ids + [self.eos])


def prepare_sections(corpus, tokenizer):
    """Объединяем токены разделов в порядке оглавления и запоминаем длину каждого."""
    sections, tokens = [], []
    known = {s["section_id"] for s in corpus}
    for node in corpus:
        data = node.copy()
        body = data.pop("text")
        text = f"{data['section_id']}. {data['title']}\n{body}"
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        data["tokens"] = len(ids)
        data["text_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        # По ссылкам проверяем разметку вопросов типа cross-reference.
        targets = re.findall(r"(?:подраздел|раздел|глав)[а-я]*\s+(\d+(?:\.\d+)*)\b", body, re.I)
        data["references"] = list(dict.fromkeys(t for t in targets if t in known))
        sections.append(data)
        tokens.extend(ids)
    return sections, tokens


def build_index(queries):
    """Сохраняем векторы чанков и вопросов для повторных запусков."""
    model = Encoder()
    sections, tokens = prepare_sections(extract(), model.tok)
    vectors = {"signature": signature(sections, queries)}
    for method in METHODS:
        chunks = make_chunks(sections, method)
        print(f"Индексация {method}, чанков {len(chunks)}", flush=True)
        vectors[method] = [model.passage(tokens[c.start:c.end]) for c in chunks]
    vectors["queries"] = {key: model.question(q) for key, q in queries.items()}

    raw = json.dumps(vectors, separators=(",", ":"), allow_nan=False).encode()
    META.write_text(json.dumps(sections, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    INDEX.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
    return sections, vectors
