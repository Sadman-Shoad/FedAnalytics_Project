from __future__ import annotations
import csv, json, random
from pathlib import Path
from collections import defaultdict
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from .config import DATA_ROOT, PROCESSED_ROOT, IMAGE_SIZE, BATCH_SIZE, SEED

MANIFEST = PROCESSED_ROOT / "manifest.json"


def load_manifest():
    if not MANIFEST.exists():
        raise FileNotFoundError("Prepared ABO dataset not found. Run setup_data.bat or setup_data.sh first.")
    data=json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not data.get("classes") or not data.get("train") or not data.get("test"):
        raise RuntimeError("Dataset manifest is incomplete. Re-run the dataset setup script.")
    return data


def resolve_record_path(value):
    """Resolve new portable paths and relocate old Linux/Windows manifests."""
    original = str(value).replace('\\', '/')
    parts = original.split('/')
    # Even an old absolute path can be safely relocated if its tail is raw/small/...
    for i in range(len(parts) - 2):
        if parts[i:i+2] == ['raw', 'small']:
            tail = parts[i+2:]
            if tail and all(x not in ('', '.', '..') for x in tail):
                candidate = DATA_ROOT / 'raw' / 'small' / Path(*tail)
                if candidate.is_file():
                    return str(candidate)
    p = Path(original)
    if not p.is_absolute() and ':' not in original and '..' not in p.parts:
        candidate = DATA_ROOT / p
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f'Image missing under current project data directory: {value}. '
        'Make sure data/raw/small was copied completely.'
    )


def _decode(path, label, training=False):
    raw=tf.io.read_file(path)
    image=tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None,None,3])
    image=tf.image.resize(image, [IMAGE_SIZE,IMAGE_SIZE], antialias=True)
    image=tf.cast(image, tf.float32)
    image=tf.keras.applications.mobilenet_v2.preprocess_input(image)
    if training:
        image=tf.image.random_flip_left_right(image, seed=SEED)
    return image, label


def make_tf_dataset(records, training=False, batch_size=BATCH_SIZE, dp=False):
    paths=[resolve_record_path(r["path"]) for r in records]
    labels=[int(r["label"]) for r in records]
    ds=tf.data.Dataset.from_tensor_slices((paths,labels))
    if training:
        ds=ds.shuffle(max(len(paths),1), seed=SEED, reshuffle_each_iteration=True)
    ds=ds.map(lambda p,y:_decode(p,y,training), num_parallel_calls=2)
    if dp:
        ds=ds.batch(batch_size, drop_remainder=True)
    else:
        ds=ds.batch(batch_size, drop_remainder=False)
    return ds.prefetch(1)


def partition_clients(train_records, num_clients, partition_type="iid", alpha=0.5, seed=SEED):
    if num_clients < 2: raise ValueError("num_clients must be at least 2")
    rng=np.random.default_rng(seed)
    by_class=defaultdict(list)
    for r in train_records: by_class[int(r["label"])].append(r)
    clients=[[] for _ in range(num_clients)]
    if partition_type == "iid":
        shuffled=list(train_records); rng.shuffle(shuffled)
        for i,r in enumerate(shuffled): clients[i % num_clients].append(r)
    elif partition_type == "dirichlet":
        if alpha <= 0: raise ValueError("Dirichlet alpha must be > 0")
        for label, items in by_class.items():
            rng.shuffle(items)
            proportions=rng.dirichlet(np.repeat(alpha,num_clients))
            # Balanced capacity correction keeps client sizes reasonably stable.
            cuts=(np.cumsum(proportions)*len(items)).astype(int)[:-1]
            for cid,part in enumerate(np.split(np.asarray(items,dtype=object),cuts)):
                clients[cid].extend(part.tolist())
        for c in clients: rng.shuffle(c)
    else: raise ValueError("partition_type must be iid or dirichlet")
    empty=[i for i,c in enumerate(clients) if len(c)==0]
    for i in empty:
        donor=max(range(num_clients),key=lambda j:len(clients[j]))
        clients[i].append(clients[donor].pop())
    return clients


def load_data():
    m=load_manifest()
    return m, m["train"], m["test"]
