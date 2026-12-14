"""用平滑后的相邻字符频数预测下一个字，观察训练和验证损失。"""
from collections import Counter
from math import log
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def pairs(paths):
    counts = Counter()
    for path in paths:
        text = path.read_text(encoding="utf-8")
        counts.update(zip(text, text[1:]))
    return counts


def fit(counts):
    totals = Counter()
    for (a, _), n in counts.items():
        totals[a] += n
    vocab = {b for _, b in counts}
    size = len(vocab) + 1  # 多留一个位置给训练集未见的目标字符

    def probability(a, b):
        return (counts[a, b] + 1) / (totals[a] + size)

    return probability, size


def loss(counts, probability):
    return -sum(n * log(probability(a, b)) for (a, b), n in counts.items()) / sum(counts.values())


if __name__ == "__main__":
    paths = sorted(DOCS.glob("01-*/*.md"))
    train, valid = pairs(paths[:-1]), pairs(paths[-1:])
    model, size = fit(train)
    print("留出文档", paths[-1].name)
    print(f"均匀预测 {log(size):.3f}，训练损失 {loss(train, model):.3f}，"
          f"验证损失 {loss(valid, model):.3f}（自然对数）")
    for a in ("模", "训"):
        row = Counter({b: n for (prev, b), n in train.items() if prev == a})
        print(a, "后最常见的 3 个字及次数", row.most_common(3))
