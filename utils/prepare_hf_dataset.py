"""Convert HuggingFace `mixedbread-ai/wikipedia-embed-en-2023-11` (41.5M x 1024
mxbai-embed-large-v1 embeddings, cosine, no queries / no ground truth) into the
parquet layout `datasets._load_parquet` consumes:

    <out-dir>/shuffle_train-{i:02d}-of-{n:02d}.parquet   id:int64, emb:list<float>
    <out-dir>/test.parquet                              id:int64, emb:list<float>
    <out-dir>/neighbors.parquet                         id:int64, neighbors_id:list<int64>

HF shards are visited in a seeded random order so topics spread across the
train set; the first shard of that order is held out and supplies the queries.
Ground truth is the exact top-k by cosine over the written float32 shards, so
it matches the bits the benchmark loads. Streaming throughout: peak RAM ~3 GB
regardless of --num; raw HF shards are deleted as soon as they are consumed
unless --keep-raw. Re-running resumes at the last completed output shard.

    python utils/prepare_hf_dataset.py --num 40000000 --out-dir /data/datasets/mxbai/40m --verify 20

Then paste the printed DATASETS entry into datasets.py and (someone with bucket
access) run the printed `aws s3 cp --recursive ...` so other machines can use
the normal s3_prefix download path.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
import datasets as ds_mod  # noqa: E402

HF_SHARDS = 721
DIM = 1024
SCHEMA = pa.schema([("id", pa.int64()), ("emb", pa.list_(pa.float32()))])


def hf_url(i):
    return ("https://huggingface.co/datasets/mixedbread-ai/wikipedia-embed-en-2023-11"
            f"/resolve/main/data/train-{i:05d}-of-{HF_SHARDS:05d}.parquet")


def download_shard(i, raw_dir, tries=3):
    path = os.path.join(raw_dir, f"hf-{i:05d}.parquet")
    for attempt in range(tries):
        try:
            ds_mod.download_http_file(hf_url(i), path)
            return path
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(30)  # HF unauthenticated 429 / CDN hiccup


def to_f32(list_col):
    """pyarrow list<double|float> column -> (n, DIM) float32. list_flatten honours slice/take offsets."""
    assert list_col.null_count == 0
    flat = pc.list_flatten(list_col).to_numpy(zero_copy_only=False)
    assert flat.size % DIM == 0
    return flat.reshape(-1, DIM).astype(np.float32, copy=False)


def emb_batches(path, skip=0, batch_size=10_000):
    """Yield (n, DIM) float32 blocks from a parquet file's `emb` column, skipping the first `skip` rows."""
    pos = 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["emb"]):
        n = b.num_rows
        if pos + n <= skip:
            pos += n
            continue
        col = b.column(0)
        if pos < skip:
            col = col.slice(skip - pos)
        pos += n
        yield to_f32(col)


def make_batch(start_id, X):
    n = len(X)
    offsets = pa.array(np.arange(0, (n + 1) * DIM, DIM, dtype=np.int32))
    emb = pa.ListArray.from_arrays(offsets, pa.array(X.ravel()))
    return pa.record_batch([pa.array(np.arange(start_id, start_id + n, dtype=np.int64)), emb], schema=SCHEMA)


def write_parquet(path, table_or_batches):
    tmp = path + ".tmp"
    with pq.ParquetWriter(tmp, SCHEMA if not isinstance(table_or_batches, pa.Table) else table_or_batches.schema,
                          compression="zstd", use_byte_stream_split=True) as w:
        if isinstance(table_or_batches, pa.Table):
            w.write_table(table_or_batches)
        else:
            for b in table_or_batches:
                w.write_batch(b)
    os.rename(tmp, path)


def train_name(j, n):
    return "shuffle_train.parquet" if n == 1 else f"shuffle_train-{j:02d}-of-{n:02d}.parquet"


def load_meta(out_dir, args):
    path = os.path.join(out_dir, "meta.json")
    if os.path.exists(path):
        meta = json.load(open(path))
        for key in ("seed", "num", "num_shards", "num_queries"):
            assert meta[key] == getattr(args, key), f"{key} differs from meta.json; use a fresh --out-dir"
        return meta
    perm = np.random.default_rng(args.seed).permutation(HF_SHARDS).tolist()
    meta = {"seed": args.seed, "num": args.num, "num_shards": args.num_shards, "num_queries": args.num_queries,
            "query_shard": perm[0], "train_shards": perm[1:],
            "progress": {"next_out": 0, "list_idx": 0, "row_offset": 0, "cursor": 0}}
    save_meta(out_dir, meta)
    return meta


def save_meta(out_dir, meta):
    tmp = os.path.join(out_dir, "meta.json.tmp")
    json.dump(meta, open(tmp, "w"), indent=1)
    os.rename(tmp, os.path.join(out_dir, "meta.json"))


def write_train(out_dir, raw_dir, meta, keep_raw, prefetch=4):
    num, n_out = meta["num"], meta["num_shards"]
    rps = math.ceil(num / n_out)
    p = meta["progress"]
    shards = meta["train_shards"]
    pool = ThreadPoolExecutor(prefetch)
    futures = {}

    def shard_path(li):
        if li >= len(shards):
            raise RuntimeError("ran out of HF shards before reaching --num")
        for k in range(li, min(li + prefetch, len(shards))):
            if k not in futures:  # not setdefault: pool.submit would be evaluated eagerly
                futures[k] = pool.submit(download_shard, shards[k], raw_dir)
        return futures.pop(li).result()

    for j in range(p["next_out"], n_out):
        target = min(rps, num - j * rps)
        final = os.path.join(out_dir, train_name(j, n_out))
        tmp = final + ".tmp"
        written = 0
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd", use_byte_stream_split=True) as w, \
                tqdm(total=target, desc=os.path.basename(final), unit="rows", ncols=80) as bar:
            while written < target:
                path = shard_path(p["list_idx"])
                exhausted = True
                for X in emb_batches(path, skip=p["row_offset"]):
                    take = min(len(X), target - written)
                    w.write_batch(make_batch(p["cursor"], X[:take]))
                    p["cursor"] += take
                    p["row_offset"] += take
                    written += take
                    bar.update(take)
                    if written == target:
                        exhausted = False  # output boundary hit; re-open this shard for the next output file
                        break
                if exhausted:
                    if not keep_raw:
                        os.remove(path)
                    p["list_idx"] += 1
                    p["row_offset"] = 0
        os.rename(tmp, final)
        p["next_out"] = j + 1
        save_meta(out_dir, meta)
    pool.shutdown(wait=False, cancel_futures=True)


def write_test(out_dir, raw_dir, meta, keep_raw):
    final = os.path.join(out_dir, "test.parquet")
    if os.path.exists(final):
        return
    path = download_shard(meta["query_shard"], raw_dir)
    tbl = pq.read_table(path, columns=["emb"])
    rng = np.random.default_rng(meta["seed"] + 1)
    idx = np.sort(rng.choice(tbl.num_rows, meta["num_queries"], replace=False))
    Q = to_f32(tbl.column("emb").take(pa.array(idx)))
    write_parquet(final, [make_batch(0, Q)])
    if not keep_raw:
        os.remove(path)


def read_test(out_dir):
    return to_f32(pq.read_table(os.path.join(out_dir, "test.parquet")).column("emb"))


def normalize(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def iter_train_chunks(out_dir, chunk_rows):
    files = sorted(f for f in os.listdir(out_dir) if f.startswith("shuffle_train"))
    for f in files:
        pf = pq.ParquetFile(os.path.join(out_dir, f))
        for b in pf.iter_batches(batch_size=chunk_rows, columns=["id", "emb"]):
            yield b.column("id").to_numpy(), normalize(to_f32(b.column("emb")))


def compute_gt(out_dir, k, chunk_rows, num):
    Q = normalize(read_test(out_dir))
    nq = len(Q)
    best_s = np.full((nq, k), -np.inf, dtype=np.float32)
    best_i = np.full((nq, k), -1, dtype=np.int64)
    with tqdm(total=num, desc="ground truth", unit="rows", ncols=80) as bar:
        for ids, X in iter_train_chunks(out_dir, chunk_rows):
            S = Q @ X.T
            if S.shape[1] > k:
                top = np.argpartition(-S, k - 1, axis=1)[:, :k]
                S, cid = np.take_along_axis(S, top, 1), ids[top]
            else:
                cid = np.broadcast_to(ids, S.shape)
            ms, mi = np.concatenate([best_s, S], 1), np.concatenate([best_i, cid], 1)
            keep = np.argpartition(-ms, k - 1, axis=1)[:, :k]
            best_s, best_i = np.take_along_axis(ms, keep, 1), np.take_along_axis(mi, keep, 1)
            bar.update(len(ids))
    order = np.argsort(-best_s, axis=1, kind="stable")
    return np.take_along_axis(best_i, order, 1)


def write_neighbors(out_dir, neighbors):
    nq, k = neighbors.shape
    offsets = pa.array(np.arange(0, (nq + 1) * k, k, dtype=np.int32))
    tbl = pa.table({"id": pa.array(np.arange(nq, dtype=np.int64)),
                    "neighbors_id": pa.ListArray.from_arrays(offsets, pa.array(neighbors.ravel()))})
    write_parquet(os.path.join(out_dir, "neighbors.parquet"), tbl)


def verify(out_dir, n, chunk_rows, num, top=10):
    """Independent re-derivation (full argsort, top-10 only) for n random queries; second full scan."""
    gt = np.array(pq.read_table(os.path.join(out_dir, "neighbors.parquet")).column("neighbors_id").to_pylist())
    Q = normalize(read_test(out_dir))
    qi = np.random.default_rng(0).choice(len(Q), min(n, len(Q)), replace=False)
    Qs = Q[qi]
    bs = np.empty((len(qi), 0), np.float32)
    bi = np.empty((len(qi), 0), np.int64)
    with tqdm(total=num, desc=f"verify x{len(qi)}", unit="rows", ncols=80) as bar:
        for ids, X in iter_train_chunks(out_dir, chunk_rows):
            S = Qs @ X.T
            ms, mi = np.concatenate([bs, S], 1), np.concatenate([bi, np.broadcast_to(ids, S.shape)], 1)
            o = np.argsort(-ms, axis=1, kind="stable")[:, :top]
            bs, bi = np.take_along_axis(ms, o, 1), np.take_along_axis(mi, o, 1)
            bar.update(len(ids))
    bad = [int(q) for q, ref in zip(qi, bi) if set(ref) != set(gt[q][:top])]
    assert not bad, f"top-{top} mismatch for queries {bad}"
    print(f"verify OK: {len(qi)} queries, top-{top} sets identical")


def print_paste_block(name, meta, out_dir, s3_prefix):
    label = name.split("-")[1]
    print(f"""
# --- paste into datasets.DATASETS ---
    "{name}": {{
        # mixedbread-ai/wikipedia-embed-en-2023-11 (mxbai-embed-large-v1); first {meta['num']:,} rows of a
        # seed={meta['seed']} shard shuffle, {meta['num_queries']} held-out queries, exact cosine GT.
        # Built by utils/prepare_hf_dataset.py.
        "type": "parquet",
        "metric": "cos",
        "dim": {DIM},
        "num": {meta['num']:_},
        "s3_prefix": "{s3_prefix}",
        "base_dir": os.path.join(DATA_DIR, "mxbai/{label}"),
    }},

# --- publish (needs write access to the bucket) ---
aws s3 cp --recursive --exclude 'meta.json' --exclude '*.tmp' --exclude 'raw/*' {out_dir} {s3_prefix}/
""")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num", type=int, required=True, help="train rows to keep (e.g. 40000000)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--raw-dir", default=None, help="where HF shards land (default <out-dir>/raw)")
    ap.add_argument("--num-queries", type=int, default=1000)
    ap.add_argument("--k", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-shards", type=int, default=None, help="output train shards (default num // 1_000_000)")
    ap.add_argument("--chunk-rows", type=int, default=100_000)
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--verify", type=int, default=0, metavar="N", help="re-check N queries (second full scan)")
    ap.add_argument("--name", default=None, help="dataset key (default mxbai-<num>m-cos)")
    ap.add_argument("--s3-prefix", default=None)
    args = ap.parse_args()

    if args.num_shards is None:
        args.num_shards = max(1, args.num // 1_000_000)
    assert 1 <= args.num_shards <= 99, "datasets._expected_parquet_files uses {i:02d}"
    if args.name is None:
        label = f"{args.num // 1_000_000}m" if args.num >= 1_000_000 else f"{args.num // 1000}k"
        args.name = f"mxbai-{label}-cos"
    if args.s3_prefix is None:
        args.s3_prefix = f"s3://enterprisedb-vector-datasets/mxbai/{args.name.split('-')[1]}"
    raw_dir = args.raw_dir or os.path.join(args.out_dir, "raw")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    meta = load_meta(args.out_dir, args)
    write_train(args.out_dir, raw_dir, meta, args.keep_raw)
    write_test(args.out_dir, raw_dir, meta, args.keep_raw)
    if not os.path.exists(os.path.join(args.out_dir, "neighbors.parquet")):
        write_neighbors(args.out_dir, compute_gt(args.out_dir, args.k, args.chunk_rows, args.num))
    if args.verify:
        verify(args.out_dir, args.verify, args.chunk_rows, args.num)
    if not args.keep_raw and not os.listdir(raw_dir):
        os.rmdir(raw_dir)
    print_paste_block(args.name, meta, args.out_dir, args.s3_prefix)


if __name__ == "__main__":
    main()
