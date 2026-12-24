"""CPU-only BEIR adapter. All raw data, predictions and caches stay local."""

import gc
import hashlib
import json
import random
import sys
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from sentence_transformers import CrossEncoder

from regintel.retrieval import SearchHit, SparseIndex
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import MODELS, SentenceTransformerEmbedder
from regintel.retrieval.evaluation import binary_metrics
from regintel.retrieval.hybrid import RERANKER_MODEL, RERANKER_REVISION, reciprocal_rank_fusion

ROOT = Path("data/evaluation/scifact-run")
SHA = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
CROSS = {
    "CE2": (RERANKER_MODEL, RERANKER_REVISION),
    "CE6": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}
DEPTHS = (10, 20, 50)


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    text: str
    document_id: str


def download():
    from urllib.request import urlretrieve

    from huggingface_hub import snapshot_download

    ROOT.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "scifact.zip"
    if not archive.exists():
        urlretrieve(
            "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
            archive,
        )
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected BEIR archive")
    for repo, rev in [(m.repository, m.revision) for m in MODELS.values()] + list(CROSS.values()):
        snapshot_download(
            repo, revision=rev, allow_patterns=["*.json", "vocab.txt", "model.safetensors"]
        )


def read(split):
    path = ROOT / "scifact.zip"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    with zipfile.ZipFile(path) as archive:

        def records(name):
            return [
                json.loads(line) for line in archive.read("scifact/" + name + ".jsonl").splitlines()
            ]

        docs = {r["_id"]: r["title"] + "\n" + r["text"] for r in records("corpus")}
        queries = {r["_id"]: r["text"] for r in records("queries")}
        gold = defaultdict(list)
        for row in archive.read(f"scifact/qrels/{split}.tsv").decode().splitlines()[1:]:
            q, d, score = row.split()
            assert score == "1" and d in docs and d not in gold[q]
            gold[q].append(d)
    ids = sorted(gold)
    random.Random(42).shuffle(ids)
    assert len(docs) == 5183 and (split == "train" or len(ids) == 300)
    return docs, {q: queries[q] for q in ids}, gold


def windows(docs, tokenizer):
    parts = []
    for d, text in docs.items():
        offsets = tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )["offset_mapping"]
        start = 0
        pos = 0
        while len(offsets) - start > 126:
            end = start + 126
            while end > start and not text[offsets[end][0] - 1].isspace():
                end -= 1
            if end == start:
                raise ValueError("word exceeds budget")
            cut = offsets[end][0]
            parts.append(Passage(f"{d}:{pos:06}", text[pos:cut], d))
            start, pos = end, cut
        parts.append(Passage(f"{d}:{pos:06}", text[pos:], d))
    return tuple(parts)


def timed(cost, key, fn, *args, **kwargs):
    t = perf_counter()
    value = fn(*args, **kwargs)
    cost[key] = (perf_counter() - t) * 1000
    return value


def encode(name):
    return SentenceTransformerEmbedder(MODELS[name], threads=4, offline=True)


def cross(name):
    repo, rev = CROSS[name]
    return CrossEncoder(
        repo,
        revision=rev,
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )


def predict(model, q, texts):
    ids = model.tokenizer([q] * len(texts), texts, truncation=False, verbose=False)["input_ids"]
    assert max(map(len, ids)) <= model.max_seq_length
    scores = model.predict([(q, t) for t in texts], batch_size=16, show_progress_bar=False)
    assert np.isfinite(scores).all()
    return scores.tolist()


def prepare(pilot):
    cost = {}
    docs, queries, _ = timed(cost, "read", read, "train")
    if pilot:
        docs = dict(list(docs.items())[:100])
    for name in MODELS:
        enc = timed(cost, name + "Load", encode, name)
        print(name, enc.max_tokens, flush=True)
        if name == "minilm-l3":
            parts = timed(cost, "split", windows, docs, enc.encoder.tokenizer)
            texts = [p.text for p in parts]
            print(len(parts), "windows", flush=True)
        vec = timed(cost, name + "Encode", enc.encode, texts)
        if not pilot:
            np.save(ROOT / (name + ".npy"), vec)
        del enc
        gc.collect()
    if pilot:
        for name in CROSS:
            model = timed(cost, name + "Load", cross, name)
            print(name, model.max_seq_length, flush=True)
            for i, q in enumerate(list(queries.values())[:3]):
                timed(cost, name + str(i), predict, model, q, texts[:20])
            del model
    cost["peakBytes"] = psutil.Process().memory_info().peak_wset
    print(cost, flush=True)
    (ROOT / ("pilot.json" if pilot else "prepare.json")).write_text(json.dumps(cost))


def best_windows(index, vector):
    best = {}
    for hit in index.search(vector, limit=len(index.chunks)):
        best.setdefault(hit.chunk.document_id, hit)
    return best


def fuse(sparse, dense, a, b):
    return [hit.chunk.chunk_id for hit in reciprocal_rank_fusion(sparse[:a], dense[:b])]


def reorder(pool, scores):
    return sorted(pool, key=lambda d: (-scores[d], d))


def quality(rows, gold):
    return np.mean(
        [binary_metrics(ids, frozenset(gold[q]), 10)["ndcg_at_k"] for q, ids in rows.items()]
    )


def choose(values):
    return min(k for k, v in values.items() if v >= max(values.values()) - 0.005)


def measure(split):
    train = split == "train"
    if not train:
        assert (ROOT / "coverage.json").exists()
        chosen = json.loads((ROOT / "choice.json").read_text())
        depth, short = chosen["depth"], chosen["short"]
    cost = {}
    docs, qs, gold = timed(cost, "read", read, split)
    if train:
        qs = dict(list(qs.items())[:60])
    first = next(iter(qs))
    samples = {q: {} for q in qs}
    warm = {}
    runs = defaultdict(dict)
    corpus = {d: Passage(d, text, d) for d, text in docs.items()}
    cost["beforeSparseBytes"] = psutil.Process().memory_info().rss
    sparse = timed(cost, "sparseBuild", SparseIndex, corpus.values())
    cost["sparseResidentBytes"] = psutil.Process().memory_info().rss
    sparse_hits = {}
    for q in [first, *qs]:
        t = warm if q == first and not sparse_hits else samples[q]
        hits = timed(t, "BM25", sparse.search, qs[q], limit=50)
        sparse_hits[q] = hits
        runs["BM25"][q] = [h.chunk.chunk_id for h in hits]
    for label, name in zip(("L3", "L6"), MODELS, strict=True):
        enc = timed(cost, label + "Load", encode, name)
        if label == "L3":
            parts = timed(cost, "split", windows, docs, enc.encoder.tokenizer)
        vec = timed(cost, label + "Read", np.load, ROOT / (name + ".npy"))
        assert vec.shape == (len(parts), enc.model.dimension)
        idx = timed(cost, label + "Build", DenseIndex, enc.model, parts, vec)
        cost[label + "Bytes"] = idx.vector_bytes
        dense_hits = {}
        winners = {}
        for i, q in enumerate([first, *qs]):
            t = samples[q] if i else warm
            vector = timed(t, label + "Embed", enc.encode, [qs[q]])[0]
            best = timed(t, label + "Search", best_windows, idx, vector)
            top = list(best)[:50]
            dense_hits[q] = [SearchHit(corpus[d], best[d].score) for d in top]
            runs[label][q] = top
            if label == "L6":
                winners[q] = {d: best[d].chunk.text for d in set(top) | set(runs["BM25"][q])}
        del enc, idx, vec
        gc.collect()
        print(label, "done", flush=True)
    pairs = {(20, 20)}
    if train:
        for n in DEPTHS:
            pairs.update([(n, n), (20, n), (n, 20)])
    else:
        pairs.add((depth, depth))
    for a, b in sorted(pairs):
        key = f"R{a}-{b}"
        for i, q in enumerate([first, *qs]):
            runs[key][q] = timed(
                samples[q] if i else warm, key, fuse, sparse_hits[q], dense_hits[q], a, b
            )
    if train:
        depth = choose({n: quality(runs[f"R{n}-{n}"], gold) for n in DEPTHS})
        short = 50
    print("fusion", depth, flush=True)
    pools = runs[f"R{depth}-{depth}"]
    for label in CROSS:
        if train and label == "CE6":
            continue
        model = timed(cost, label + "Load", cross, label)

        def score(query, ids, model=model):
            scores = predict(model, qs[query], [winners[query][d] for d in ids])
            return dict(zip(ids, scores, strict=True))

        for i, q in enumerate([first, *qs]):
            pool = pools[q][:short]
            t = samples[q] if i else warm
            scores = timed(t, label, score, q, pool)
            for size in DEPTHS if train else [short]:
                runs[label + "-" + str(size)][q] = timed(
                    t, label + "Sort" + str(size), reorder, pool[:size], scores
                )
            if label == "CE2":
                control = runs["R20-20"][q][:20]
                missing = [d for d in control if d not in scores]
                if missing:
                    scores.update(score(q, missing))
                runs["control"][q] = reorder(control, scores)
            if train and 0 < i <= 10:
                for n in DEPTHS:
                    timed(t, "live" + str(n), score, q, pool[:n])
            if i % 50 == 0:
                print(label, i, flush=True)
        del model
        gc.collect()
    if train:
        short = choose({n: quality(runs[f"CE2-{n}"], gold) for n in DEPTHS})
        (ROOT / "choice.json").write_text(json.dumps(dict(depth=depth, short=short)))
        print("shortlist", short)
    cost["peakBytes"] = psutil.Process().memory_info().peak_wset
    (ROOT / (split + ".json")).write_text(
        json.dumps(dict(cost=cost, samples=samples, warm=warm, runs=runs))
    )


def sensitivity():
    """Supplement capped pools with actual 10/20/50 reranking on fixed RRF50 train pools."""
    docs, qs, gold = read("train")
    train = json.loads((ROOT / "train.json").read_text())
    pool = train["runs"]["R50-50"]
    enc = encode("minilm-l6")
    parts = windows(docs, enc.encoder.tokenizer)
    idx = DenseIndex(enc.model, parts, np.load(ROOT / "minilm-l6.npy"))
    passages = {}
    for q in pool:
        best = best_windows(idx, enc.encode([qs[q]])[0])
        passages[q] = [best[d].chunk.text for d in pool[q][:50]]
    del enc, idx
    model = cross("CE2")
    times = {n: [] for n in DEPTHS}
    runs = {n: {} for n in DEPTHS}
    for i, q in enumerate(pool):
        assert len(passages[q]) == 50
        for n in DEPTHS if i <= 10 else [50]:
            t = perf_counter()
            values = predict(model, qs[q], passages[q][:n])
            if 0 < i <= 10:
                times[n].append(1000 * (perf_counter() - t))
        scores = dict(zip(pool[q][:50], values, strict=True))
        for n in DEPTHS:
            runs[n][q] = reorder(pool[q][:n], scores)
    (ROOT / "sensitivity.json").write_text(json.dumps(dict(runs=runs, times=times)))


def replay():
    """Independent live, single-query pipeline check for the timing subset."""
    chosen = json.loads((ROOT / "choice.json").read_text())
    depth, short = chosen["depth"], chosen["short"]
    runs = json.loads((ROOT / "test.json").read_text())["runs"]
    docs, qs, _ = read("test")
    corpus = {d: Passage(d, text, d) for d, text in docs.items()}
    sparse = SparseIndex(corpus.values())
    costs = {}
    first = next(iter(qs))
    for label, name in zip(("L3", "L6"), MODELS, strict=True):
        enc = encode(name)
        if label == "L3":
            parts = windows(docs, enc.encoder.tokenizer)
        idx = DenseIndex(enc.model, parts, np.load(ROOT / (name + ".npy")))
        for method in ["BM25", "L3"] if label == "L3" else ["L6", f"R{depth}-{depth}", *CROSS]:
            model = cross(method) if method in CROSS else None
            key = f"{method}-{short}" if model else method
            times = []
            for q in [first, *list(qs)[:20]]:
                query = qs[q]
                start = perf_counter()
                if method == "BM25":
                    ids = [h.chunk.chunk_id for h in sparse.search(query, limit=10)]
                else:
                    best = best_windows(idx, enc.encode([query])[0])
                    ids = list(best)[:10]
                    if method != label:
                        dense = [SearchHit(corpus[d], best[d].score) for d in list(best)[:depth]]
                        ids = fuse(sparse.search(query, limit=depth), dense, depth, depth)
                        if model:
                            ids = ids[:short]
                            scores = predict(model, query, [best[d].chunk.text for d in ids])
                            ids = reorder(ids, dict(zip(ids, scores, strict=True)))
                ids = ids[:10]
                times.append(1000 * (perf_counter() - start))
                assert ids == runs[key][q][:10], (key, q)
            costs[key] = times[1:]
            del model
        del idx, enc
    (ROOT / "live.json").write_text(json.dumps(costs))


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(4)
    stage = sys.argv[1]
    if stage == "sensitivity":
        sensitivity()
    elif stage == "replay":
        replay()
    elif stage == "download":
        download()
    elif stage in ("pilot", "prepare"):
        prepare(stage == "pilot")
    elif stage in ("train", "test"):
        measure(stage)
    else:
        raise ValueError(stage)
