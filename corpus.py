"""Восстановление глав 5–7 по закладкам русского PDF PostgreSQL 17.6."""
import hashlib
import json
import re
import shutil
import subprocess
import urllib.request
from contextlib import closing

from config import FIRST_PAGE, LAST_PAGE, PDF_SHA, PDF_URL, WORK


def fetch(url, name, sha256):
    """Файлы хранятся локально. Не используем случайно изменившийся источник."""
    WORK.mkdir(exist_ok=True)
    path = WORK / name
    candidate = path if path.exists() else path.with_suffix(".part")
    if not path.exists():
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
        raise ValueError(f"Контрольная сумма {name} не совпала. Проверить источник: {url}")
    if candidate != path:
        candidate.replace(path)
    return path


def normalise(text):
    return " ".join(text.replace("\x02", "").split())


def page_text(doc, page_no):
    """Убираем повторные заголовки и номера страниц. В PDF перенос обозначен 0x02."""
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
        end = nodes[i+1][0] if i+1 < len(nodes) else len(whole)
        if end < begin + size:
            raise ValueError("Нарушен порядок заголовков")
        last = max(p for p, off in offsets.items() if off < end)
        # Только собственный текст. Текст дочерних разделов не копируется родителю.
        sections.append(dict(section_id=sid, parent_id=sid.rpartition(".")[0] or None,
                             title=title, first_page=n, last_page=last,
                             text=whole[begin+size:end].strip()))
    if len(sections) != 83 or nodes[0][0] != 0:
        raise ValueError("В выбранных главах ожидается 83 раздела")
    (WORK / "corpus.json").write_text(json.dumps(sections, ensure_ascii=False, indent=2)
                                     + "\n", encoding="utf-8")
    return sections


if __name__ == "__main__":
    print(f"Разделов: {len(extract())}. Текст сохранён в work/corpus.json")
