import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import zlib

import numpy as np


ALPHABET = " !,.?абвгдежзийклмнопрстуфхцчшщъыьэюяё"
SYMBOL_IDS = str.maketrans({symbol: index for index, symbol in enumerate(ALPHABET, 1)})
MAX_ORDER = 13
UNSUPPORTED = re.compile(r"[^" + ALPHABET + r"\s]")
WHITESPACE = re.compile(r"\s")
ARTICLE_HEADER = re.compile(
    r"^===== [^\r\n]+ =====\nhttps://ru\.wikipedia\.org/wiki/\S+\n\n", re.MULTILINE
)
ENTRY = np.dtype([("head", "<u8"), ("tail", "<u8"), ("count", "<u4")])
TAIL_MASK = (1 << 48) - 1


def encode(corpus, plain):
    text = corpus.read_text(encoding="utf-8-sig")
    if plain:
        records = [text]
    else:
        if not ARTICLE_HEADER.match(text):
            raise ValueError("Ожидается корпус из задания 1. Для обычного TXT добавьте --plain.")
        records = ARTICLE_HEADER.split(text)[1:]

    encoded = bytearray()
    for article in records:
        article = WHITESPACE.sub(" ", article.lower().strip())
        article = UNSUPPORTED.sub("\0", article)
        encoded.extend(article.translate(SYMBOL_IDS).encode("latin-1"))
        encoded.append(0)
    return encoded, len(records)


def sorted_windows(encoded):
    size = len(encoded)
    if size > np.iinfo(np.uint32).max:
        raise ValueError("Входной текст после нормализации должен быть меньше 4 ГиБ.")

    encoded.extend(b"\0" * MAX_ORDER)
    symbols = np.frombuffer(encoded, dtype=np.uint8)
    words = np.lib.stride_tricks.sliding_window_view(symbols, 8).view(">u8").ravel()
    positions = np.flatnonzero(symbols[:size])
    head = words[positions].astype(np.uint64)
    tail = words[positions + 6].astype(np.uint64) & TAIL_MASK
    order = np.lexsort((tail, head))
    return head[order], tail[order]


def unique_counts(head, tail):
    changed = np.empty(head.size, dtype=bool)
    changed[0] = True
    changed[1:] = head[1:] != head[:-1]
    if tail is not None:
        changed[1:] |= tail[1:] != tail[:-1]

    starts = np.flatnonzero(changed)
    entries = np.zeros(starts.size, dtype=ENTRY)
    entries["head"] = head[starts]
    if tail is not None:
        entries["tail"] = tail[starts]
    entries["count"] = np.diff(starts, append=head.size)
    return entries


def store(db, depth, bucket, entries):
    db.execute(
        "INSERT INTO frequencies VALUES (?, ?, ?)",
        (depth, bucket, zlib.compress(entries.tobytes(), level=1)),
    )


def count_pair(db, bucket, head, tail):
    valid = np.ones(head.size, dtype=bool)
    for depth in range(2, MAX_ORDER + 1):
        size = depth + 1
        if size <= 8:
            keys = head >> (8 * (8 - size))
            valid &= (keys & 255) != 0
            valid_keys = keys[valid]
            if not valid_keys.size:
                break
            entries = unique_counts(valid_keys, None)
        else:
            keys = tail >> (8 * (14 - size))
            valid &= (keys & 255) != 0
            valid_keys = keys[valid]
            if not valid_keys.size:
                break
            entries = unique_counts(head[valid], valid_keys)
        store(db, depth, bucket, entries)


def write_frequencies(db, head, tail):
    db.execute(
        """
        CREATE TABLE frequencies (
            prefix_length INTEGER NOT NULL,
            bucket INTEGER NOT NULL,
            entries BLOB NOT NULL,
            PRIMARY KEY (prefix_length, bucket)
        ) WITHOUT ROWID
        """
    )
    db.execute("PRAGMA user_version = 1")
    ids = np.arange(1, len(ALPHABET) + 2, dtype=np.uint64)
    first_limits = np.searchsorted(head, ids << 56)
    global_entries = np.zeros(len(ALPHABET), dtype=ENTRY)
    global_entries["head"] = ids[:-1]
    global_entries["count"] = np.diff(first_limits)
    store(db, 0, 0, global_entries)

    for first in range(1, len(ALPHABET) + 1):
        start, stop = first_limits[first - 1:first + 1]
        if start == stop:
            continue
        chunk_head, chunk_tail = head[start:stop], tail[start:stop]
        second_limits = np.searchsorted(chunk_head, (first << 56) | (ids << 48))
        counts = np.diff(second_limits)
        seen = counts != 0
        if not seen.any():
            continue

        entries = np.zeros(np.count_nonzero(seen), dtype=ENTRY)
        entries["head"] = (first << 8) | ids[:-1][seen]
        entries["count"] = counts[seen]
        store(db, 1, first, entries)
        for second in ids[:-1][seen].tolist():
            begin, end = second_limits[second - 1:second + 1]
            count_pair(db, (first << 8) | second, chunk_head[begin:end], chunk_tail[begin:end])


def build(args):
    destination = args.database.resolve()
    if destination.exists():
        raise FileExistsError(f"Файл уже существует: {destination}")

    encoded, article_count = encode(args.corpus, args.plain)
    print(f"Текстов: {article_count}. Сортирую последовательности.", flush=True)
    head, tail = sorted_windows(encoded)
    if not head.size:
        raise ValueError("В тексте нет допустимых символов.")
    del encoded

    print(f"Символов: {head.size:,}. Считаю частоты для длин от 0 до 13.", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".markov-", dir=destination.parent) as temp:
        staging = Path(temp) / "frequencies.sqlite3"
        with closing(sqlite3.connect(staging)) as db, db:
            write_frequencies(db, head, tail)
        os.link(staging, destination)
    print(destination)


def probabilities(database, prefix):
    prefix = prefix.lower()
    depth = len(prefix)
    if depth > MAX_ORDER or any(symbol not in ALPHABET for symbol in prefix):
        raise ValueError("Префикс должен состоять из 0–13 допустимых символов.")
    key = prefix.translate(SYMBOL_IDS).encode("latin-1")

    bucket = int.from_bytes(key[:2], "big")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute(
            "SELECT entries FROM frequencies WHERE prefix_length = ? AND bucket = ?",
            (depth, bucket),
        ).fetchone()
    if row is None:
        raise ValueError("У этого префикса в корпусе нет продолжений.")

    entries = np.frombuffer(zlib.decompress(row[0]), dtype=ENTRY)
    if depth < 8:
        keys = entries["head"]
        prefix_value = int.from_bytes(key, "big")
    else:
        first_eight = np.uint64(int.from_bytes(key[:8], "big"))
        begin = entries["head"].searchsorted(first_eight, side="left")
        end = entries["head"].searchsorted(first_eight, side="right")
        entries = entries[begin:end]
        keys = entries["tail"]
        prefix_value = int.from_bytes(key[8:], "big")

    lower = np.uint64(prefix_value << 8)
    upper = np.uint64((prefix_value + 1) << 8)
    begin, end = keys.searchsorted([lower, upper])
    counts = dict(zip((keys[begin:end] & 255).tolist(), entries["count"][begin:end].tolist()))
    total = sum(counts.values())
    if not total:
        raise ValueError("У этого префикса в корпусе нет продолжений.")
    return [
        {"symbol": symbol, "count": counts.get(index, 0), "probability": counts.get(index, 0) / total}
        for index, symbol in enumerate(ALPHABET, 1)
    ]


def main():
    parser = argparse.ArgumentParser(description="Частоты символов для префиксов длиной 0–13")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("build", help="посчитать частоты и сохранить их в SQLite")
    create.add_argument("corpus", type=Path)
    create.add_argument("database", type=Path)
    create.add_argument("--plain", action="store_true", help="обработать TXT как один текст")
    query = commands.add_parser("query", help="вывести вероятности для одного префикса")
    query.add_argument("database", type=Path)
    query.add_argument("prefix", nargs="?", default="", help="без префикса выводятся общие вероятности")
    args = parser.parse_args()
    try:
        if args.command == "build":
            build(args)
        else:
            print(json.dumps(probabilities(args.database, args.prefix), ensure_ascii=False, indent=2))
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
