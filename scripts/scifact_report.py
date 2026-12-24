"""Recompute aggregates from saved rankings without repeating model inference."""

import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scifact import ROOT, choose, encode, read

from regintel.retrieval import terms
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.evaluation import binary_metrics

KS = (1, 3, 5, 10)


def dist(values):
    return np.percentile(list(values), [0, 25, 50, 75, 100]).tolist()


def duplicates(tokens):
    return sum(n * (n - 1) // 2 for n in Counter(map(tuple, tokens)).values())


def near_pairs(token_lists):
    # Length bound and sorted prefix filter for set Jaccard >= 0.9.
    from collections import defaultdict

    bags = [set(t) for t in token_lists]
    freq = Counter(t for bag in bags for t in bag)
    postings = defaultdict(list)
    count = 0
    for i, bag in enumerate(bags):
        prefix = sorted(bag, key=lambda t: (freq[t], t))[: len(bag) // 10 + 1]
        for j in {j for t in prefix for j in postings[t]}:
            other = bags[j]
            if 10 * min(len(bag), len(other)) >= 9 * max(len(bag), len(other)):
                count += 10 * len(bag & other) >= 9 * len(bag | other)
        for t in prefix:
            postings[t].append(i)
    return count


def features(docs, qs, gold):
    dt = {k: terms(v) for k, v in docs.items()}
    qt = {k: terms(v) for k, v in qs.items()}
    rows = {}
    for q, t in qt.items():
        if gold[q]:
            overlap = [len(set(t) & set(dt[d])) / len(set(t)) for d in gold[q]]
            rows[q] = [
                np.mean(overlap),
                len(t),
                np.mean([len(dt[d]) for d in gold[q]]),
                len(gold[q]),
            ]
    stats = dict(
        documents=len(dt),
        queries=len(qt),
        judgments=sum(len(gold[q]) for q in qs),
        positives=dict(Counter(len(gold[q]) for q in qs)),
        docTerms=dist(map(len, dt.values())),
        queryTerms=dist(map(len, qt.values())),
        overlap=dist(r[0] for r in rows.values()),
        nearDocPairs=near_pairs(dt.values()),
        nearQueryPairs=near_pairs(qt.values()),
        duplicateDocPairs=duplicates(dt.values()),
        duplicateQueryPairs=duplicates(qt.values()),
        sameBagDocPairs=duplicates(map(sorted, dt.values())),
        sameBagQueryPairs=duplicates(map(sorted, qt.values())),
    )
    return rows, stats


def limits(rows):
    x = np.array(list(rows.values()))
    return [
        np.quantile(x[:, 0], [1 / 3, 2 / 3]).tolist(),
        [np.median(x[:, 1])],
        [np.median(x[:, 2])],
        [1],
    ]


def groups(rows, thresholds, runs):
    result = {}
    for i, names in enumerate(
        [
            ["low", "medium", "high"],
            ["shortQ", "longQ"],
            ["shortD", "longD"],
            ["single", "multiple"],
        ]
    ):
        for j, name in enumerate(names):
            ids = [q for q, row in rows.items() if np.searchsorted(thresholds[i], row[i]) == j]
            result[name] = {"n": len(ids)}
            if ids:
                for method, values in runs.items():
                    result[name][method] = np.mean([values[q]["N10"] for q in ids])
    return result


def metrics(runs, gold, docs):
    import pytrec_eval

    scores = {}
    for method, ranking in runs.items():
        rows = {}
        assert set(ranking) == set(next(iter(runs.values())))
        judgments = {q: dict.fromkeys(gold[q], 1) for q in ranking if gold[q]}
        for k in KS:
            check = pytrec_eval.RelevanceEvaluator(
                judgments, {f"P.{k}", f"recall.{k}", f"ndcg_cut.{k}", "recip_rank"}
            )
            reference = check.evaluate(
                {q: {d: float(k - i) for i, d in enumerate(ranking[q][:k])} for q in judgments}
            )
            for q in judgments:
                assert all(d in docs for d in ranking[q])
                got = binary_metrics(ranking[q], frozenset(gold[q]), k)
                for key, ref, code in [
                    ("recall", f"recall_{k}", "R"),
                    ("precision", f"P_{k}", "P"),
                    ("ndcg", f"ndcg_cut_{k}", "N"),
                    ("mrr", "recip_rank", "M"),
                ]:
                    value = got[key + "_at_k"]
                    assert abs(value - reference[q][ref]) < 1e-10
                    rows.setdefault(q, {})[code + str(k)] = value
        scores[method] = rows
    return scores


def paired(scores):
    qs = sorted(next(iter(scores.values())))
    draws = np.random.default_rng(42).integers(len(qs), size=(2000, len(qs)))
    result = {}
    for a, b in combinations(scores, 2):
        x, y = [np.array([scores[m][q]["N10"] for q in qs]) for m in (a, b)]
        delta = y - x
        result[b + " minus " + a] = dict(
            delta=delta.mean(),
            relative=delta.mean() / x.mean() if x.mean() else None,
            wtl=[int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
            ci=np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist(),
        )
    return result


def aggregate(scores):
    return {
        m: {k: np.mean([v[k] for v in rows.values()]) for k in next(iter(rows.values()))}
        for m, rows in scores.items()
    }


def audit_tokens(enc, docs, qs):
    rows = {}
    for name, items in [("documents", docs), ("queries", qs)]:
        lens = enc.token_lengths(list(items.values()))
        rows[name] = dict(
            tokens=dist(lens),
            over128=sum(n > 128 for n in lens),
            over256=sum(n > 256 for n in lens),
            over512=sum(n > 512 for n in lens),
        )
    return rows


def iam(enc):
    path = Path("evaluation/development-baseline-v2/results.json")
    raw = json.loads(path.read_bytes())
    docs = {}
    lengths = []
    for key, sha in raw["input_sha256"].items():
        file = Path(key.replace(chr(92), "/"))
        assert hashlib.sha256(file.read_bytes()).hexdigest() == sha
        if key.endswith(".npz"):
            chunks = DenseIndex.load(file).chunks
            docs.update({c.chunk_id: c.text for c in chunks})
            lengths.append(sum(len(terms(c.text)) for c in chunks))
    rankings = raw["conditions"]["document"]["queries"]
    items = rankings["bm25"]
    qs = {q: r["query"] for q, r in items.items()}
    gold = {q: list(r["relevant_ranks"]) for q, r in items.items()}
    rows, stats = features(docs, qs, gold)
    runs = {
        m: {q: [h["id"] for h in r["ranking"]] for q, r in items.items()}
        for m, items in rankings.items()
    }
    scores = metrics(runs, gold, docs)
    stats.update(
        tokens=audit_tokens(enc, docs, qs),
        policyTerms=lengths,
        hardNegativeLinks=sum(len(r["hard_negative_ids"]) for r in items.values()),
        groups=groups(rows, limits(rows), scores),
        thresholds=limits(rows),
        means=aggregate(scores),
    )
    return stats


def setup():
    docs, qs, gold = read("train")
    rows, stats = features(docs, qs, gold)
    enc = encode("minilm-l3")
    result = dict(train=stats, thresholds=limits(rows), tokens=audit_tokens(enc, docs, qs))
    if "--iam" in sys.argv:
        result["iam"] = iam(enc)
    (ROOT / "coverage.json").write_text(json.dumps(result))
    print(result["thresholds"], stats)


def load(stem):
    return json.loads((ROOT / (stem + ".json")).read_text())


def summary(split, base):
    docs, qs, gold = read(split)
    raw = load(split)
    runs = raw["runs"]
    assert len(runs["BM25"]) == (60 if split == "train" else 300)
    expected = list(qs)[:60] if split == "train" else list(qs)
    assert list(runs["BM25"]) == expected
    for q in expected:
        assert set(runs["control"][q]) == set(runs["R20-20"][q][:20])
        for method, rankings in runs.items():
            if method.startswith("CE"):
                n = int(method.split("-")[1])
                depth = base["choice"]["depth"]
                assert set(rankings[q]) == set(runs[f"R{depth}-{depth}"][q][:n])
    scores = metrics(runs, gold, docs)
    (ROOT / (split + "-metrics.json")).write_text(json.dumps(scores))
    result = dict(
        means=aggregate(scores),
        cost=raw["cost"],
        cold=raw["warm"],
        rankingDigest=hashlib.sha256(json.dumps(runs, sort_keys=True).encode()).hexdigest(),
    )
    samples = list(raw["samples"].values())
    if split == "train":
        result["liveMs"] = {
            n: np.percentile([s["live" + str(n)] for s in samples[:10]], [50, 95]).tolist()
            for n in (10, 20, 50)
        }
        for label, pattern in [("depth", "R{0}-{0}"), ("short", "CE2-{0}")]:
            values = {n: result["means"][pattern.format(n)]["N10"] for n in (10, 20, 50)}
            assert choose(values) == base["choice"][label]
        extra = load("sensitivity")
        result["fixed50"] = aggregate(metrics(extra["runs"], gold, docs))
        result["fixed50Ms"] = {
            n: np.percentile(t, [50, 95]).tolist() for n, t in extra["times"].items()
        }
        result["poolRecall"] = {}
        for m, rankings in runs.items():
            if m in ("BM25", "L6") or m.startswith("R"):
                result["poolRecall"][m] = {
                    k: np.mean(
                        [
                            len(set(ids[:k]) & set(gold[q])) / len(gold[q])
                            for q, ids in rankings.items()
                        ]
                    )
                    for k in (10, 20, 50)
                }
        return result
    rows, stats = features(docs, qs, gold)
    enc = encode("minilm-l3")
    stats["queryTokens"] = dist(enc.token_lengths(list(qs.values())))
    train_q = read("train")[1]
    shared = Counter(tuple(terms(t)) for t in train_q.values())
    stats["matchesTrain"] = sum(shared[tuple(terms(t))] > 0 for t in qs.values())
    result.update(
        stats=stats, groups=groups(rows, base["thresholds"], scores), paired=paired(scores)
    )
    depth, short = base["choice"]["depth"], base["choice"]["short"]
    key = f"R{depth}-{depth}"
    total = {"BM25": ["BM25"], "L3": ["L3Embed", "L3Search"], "L6": ["L6Embed", "L6Search"]}
    total[key] = total["BM25"] + total["L6"] + [key]
    for label in ("CE2", "CE6"):
        total[label] = total[key] + [label, label + "Sort" + str(short)]
    result["totalMs"] = {
        m: np.percentile([sum(s[k] for k in keys) for s in samples[:20]], [50, 95]).tolist()
        for m, keys in total.items()
    }
    result["stageMs"] = {
        m: np.percentile([s[m] for s in samples[:20]], [50, 95]).tolist() for m in samples[0]
    }
    result["missAll"] = sum(all(not scores[m][q]["R10"] for m in scores) for q in qs)
    return result


def chart(data):
    """Local, self-contained SVG built from the same six live runs."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 270">',
        '<rect width="700" height="270" fill="#f8fafc"/>',
        '<g fill="#17324d" font-family="sans-serif" font-size="14">',
        '<text x="20" y="28" font-weight="bold">SciFact · 300 queries</text>',
        '<text x="190" y="28">nDCG@10 · scale 0–1</text>',
        '<text x="535" y="28">CPU p50 · 20 queries</text>',
    ]
    for i, (key, times) in enumerate(data["liveMs"].items()):
        score = data["testResults"]["means"][key]["N10"]
        y = 64 + 36 * i
        title = key.replace("CE", "RRF + CE").replace(
            "R" + str(data["choice"]["depth"]) + "-", "RRF "
        )
        svg.extend(
            [
                f'<text x="20" y="{y}">{title}</text>',
                f'<rect x="190" y="{y - 13}" width="270" height="14" fill="#dce5ef"/>',
                f'<rect x="190" y="{y - 13}" width="{270 * score:.2f}" height="14" fill="#077"/>',
                f'<text x="470" y="{y}">{score:.3f}</text>',
                f'<text x="570" y="{y}">{times[0]:.1f} ms</text>',
            ]
        )
    (ROOT / "quality.svg").write_text("\n".join([*svg, "</g></svg>"]), encoding="utf8")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "reference"))
    if sys.argv[1] == "audit":
        setup()
    elif sys.argv[1] == "report":
        data = load("coverage")
        data["liveMs"] = {k: np.percentile(v, [50, 95]).tolist() for k, v in load("live").items()}
        data.update(choice=load("choice"), prepare=load("prepare"))
        for split in ("train", "test"):
            data[split + "Results"] = summary(split, data)
        for name in ("minilm-l3", "minilm-l6"):
            path = ROOT / (name + ".npy")
            data[name] = dict(
                bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
        chart(data)
        (ROOT / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
