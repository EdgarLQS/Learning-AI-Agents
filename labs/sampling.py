"""用同一组分数观察温度和 Top-p。只依赖 Python 标准库。"""
from argparse import ArgumentParser
from math import exp, fsum, isclose


def softmax(logits, temperature):
    if temperature <= 0:
        raise ValueError("温度必须为正，贪婪解码可直接取最大值")
    peak = max(logits)
    weights = [exp((x - peak) / temperature) for x in logits]
    total = fsum(weights)
    return [w / total for w in weights]


def nucleus(distribution, p):
    """返回保留的候选及其原始概率，包含达到阈值的那一项。"""
    if not 0 < p <= 1:
        raise ValueError("p 应当在 (0, 1] 内")
    kept = {}
    mass = 0.0
    for word, prob in sorted(distribution.items(), key=lambda pair: -pair[1]):
        kept[word] = prob
        mass += prob
        if mass >= p or isclose(mass, p, rel_tol=1e-15):
            break
    return kept


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--p", type=float, default=0.9)
    args = parser.parse_args()
    for temp in (0.5, 1, 2):
        probs = softmax([3, 1, 0.1], temp)
        print(f"T={temp} 时的概率", [round(q, 4) for q in probs])

    example = {"很好": .35, "不错": .28, "晴朗": .15, "暖和": .08,
               "炎热": .05, "凉爽": .04, "多云": .03, "阴": .02}
    if not 0 < args.p <= 1:
        parser.error("--p 应当在 (0, 1] 内")
    chosen = nucleus(example, args.p)
    mass = fsum(chosen.values())
    print(f"另一组分布取 p={args.p}，保留 {len(chosen)} 个候选，累计概率 {mass:.2f}")
    print("重新归一化后", {w: round(q / mass, 4) for w, q in chosen.items()})
