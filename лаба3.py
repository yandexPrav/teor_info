import argparse
from functools import lru_cache
from pathlib import Path
import random
import sqlite3

from лаба2 import MAX_ORDER, UNSUPPORTED, WHITESPACE, probabilities


def generate(start, database, length=250, order=MAX_ORDER, seed=None):
    if length < 0:
        raise ValueError("Число новых символов должно быть неотрицательным.")
    if not 0 <= order <= MAX_ORDER:
        raise ValueError(f"Длина префикса должна быть от 0 до {MAX_ORDER}.")

    rng = random.Random(seed)
    normalized = WHITESPACE.sub(" ", start.lower())
    context = UNSUPPORTED.sub("\0", normalized).rsplit("\0", 1)[-1][-order:] if order else ""

    @lru_cache(maxsize=1024)
    def distribution(prefix):
        try:
            rows = probabilities(database, prefix)
        except ValueError:
            if not prefix:
                raise
            return None

        observed = [(row["symbol"], row["probability"]) for row in rows if row["count"]]
        symbols, weights = zip(*observed)
        return symbols, weights

    result = [start]
    for _ in range(length):
        # If this context was never followed by a symbol, try its shorter suffix.
        prefix = context
        while (options := distribution(prefix)) is None:
            prefix = prefix[1:]
        symbols, weights = options
        symbol = rng.choices(symbols, weights=weights, k=1)[0]
        result.append(symbol)
        if order:
            context = (context + symbol)[-order:]

    return "".join(result)


def main():
    parser = argparse.ArgumentParser(description="Продолжение русского текста цепью Маркова")
    parser.add_argument("--db", type=Path, default=Path("data/frequencies.sqlite3"),
                        help="база частот из лабораторной 2")
    parser.add_argument("--text", help="начало текста; без этого параметра программа попросит ввод")
    parser.add_argument("--length", type=int, default=250, help="сколько символов добавить")
    parser.add_argument("--order", type=int, default=MAX_ORDER, help="максимальная длина префикса (0–13)")
    parser.add_argument("--seed", type=int, help="число для воспроизводимой генерации")
    args = parser.parse_args()

    try:
        start = args.text if args.text is not None else input("Введите начало текста: ")
        print(generate(start, args.db, args.length, args.order, args.seed))
    except (OSError, EOFError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
