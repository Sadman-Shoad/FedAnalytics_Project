from __future__ import annotations

import csv
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split

TARGETS = ['CELLULAR_PHONE_CASE', 'SHOES', 'CHAIR', 'BACKPACK', 'WATCH']
BASE = 'https://amazon-berkeley-objects.s3.amazonaws.com/'
ARCHIVES = {
    'abo-listings.tar': BASE + 'archives/abo-listings.tar',
    'abo-images-small.tar': BASE + 'archives/abo-images-small.tar',
}


def find_data_directory():
    """Find the existing dataset near this script, without scanning the whole disk."""
    script = Path(__file__).resolve()
    roots = [script.parent, *script.parents]
    candidates = []
    for root in roots:
        candidates.extend((root / 'data', root / 'FedAnalytics_Project' / 'data'))
        # Covers a ZIP unzipped one level deeper than the script's project.
        if root.is_dir() and root.name == 'FedAnalytics_Full_Project':
            candidates.append(root / 'FedAnalytics_Project' / 'data')
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / 'raw' / 'metadata').is_dir() and (candidate / 'raw' / 'small').is_dir():
            print('[FOUND] Data directory:', candidate)
            return candidate
    raise FileNotFoundError(
        'Could not locate data/raw/metadata and data/raw/small near '
        f'{script}. Keep the data folder inside FedAnalytics_Project or a parent folder.'
    )


def read_listings(metadata_dir):
    paths = sorted(p for p in metadata_dir.rglob('*') if p.is_file()
                   and p.name.startswith('listings_')
                   and (p.name.endswith('.json.gz') or p.name.endswith('.jsonl.gz')
                        or p.name.endswith('.json') or p.name.endswith('.jsonl')))
    if not paths:
        raise RuntimeError(f'No listings_*.json.gz files found in {metadata_dir}')
    print(f'[index] Reading {len(paths)} listing files from {metadata_dir}')
    for path in paths:
        opener = gzip.open if path.suffix == '.gz' else open
        try:
            with opener(path, 'rt', encoding='utf-8') as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise RuntimeError(f'Invalid JSON at {path}:{line_number}: {error}') from error
                    if isinstance(item, dict) and item.get('main_image_id') and item.get('product_type'):
                        yield item
        except (EOFError, OSError) as error:
            raise RuntimeError(f'Damaged metadata archive: {path}: {error}') from error


def get_type(item):
    values = item.get('product_type') or []
    if isinstance(values, (str, dict)):
        values = [values]
    for entry in values:
        value = entry.get('value', '') if isinstance(entry, dict) else entry
        label = str(value).strip().upper().replace(' ', '_')
        if label:
            return label
    return ''


def load_mapping(metadata_dir):
    """Load ABO image paths; detect gzip by magic bytes, not filename extension."""
    import io

    plain = metadata_dir / 'images.csv'
    compressed = metadata_dir / 'images.csv.gz'
    candidates = [p for p in (plain, compressed) if p.is_file()]
    if not candidates:
        raise FileNotFoundError(f'Missing images.csv and images.csv.gz in {metadata_dir}')

    failures = []
    for csv_path in candidates:
        print('[index] Loading image ID/path mapping:', csv_path)
        mapping = {}
        try:
            with csv_path.open('rb') as raw_handle:
                is_gzip = raw_handle.read(2) == b'\x1f\x8b'
                raw_handle.seek(0)
                binary_handle = gzip.GzipFile(fileobj=raw_handle) if is_gzip else raw_handle
                with binary_handle:
                    with io.TextIOWrapper(binary_handle, encoding='utf-8-sig', newline='') as handle:
                        reader = csv.DictReader(handle)
                        fields = [field.strip() for field in (reader.fieldnames or [])]
                        if not {'image_id', 'path'}.issubset(fields):
                            raise ValueError(f'Expected image_id and path columns, got {fields}')
                        for row in reader:
                            image_id = (row.get('image_id') or '').strip()
                            rel = (row.get('path') or '').strip()
                            if image_id and rel:
                                mapping[image_id] = rel
            # Reaching EOF successfully also verifies a gzip trailer.
            if not mapping:
                raise ValueError('No usable image mappings')
            print(f'[index] {len(mapping):,} mappings loaded (gzip={is_gzip})')
            return mapping
        except (EOFError, OSError, UnicodeError, csv.Error, ValueError) as error:
            failures.append(f'{csv_path}: {type(error).__name__}: {error}')
            print(f'[warning] Could not read mapping: {failures[-1]}')

    raise RuntimeError(
        'Both local image mapping files failed.\n' + '\n'.join(failures) +
        '\nRe-obtain a complete images.csv or images.csv.gz and verify it before retrying.'
    )


def resolve_image(relative_path, small_dir):
    """Resolve ABO mapping paths, disallowing paths outside the small directory."""
    raw_parts = Path(relative_path.replace('\\', '/')).parts
    parts = list(raw_parts)
    if not parts or Path(relative_path).is_absolute() or '..' in parts:
        return None
    # Mapping versions may start at images/small/, small/, or at a shard folder.
    if len(parts) >= 2 and parts[:2] == ['images', 'small']:
        parts = parts[2:]
    elif parts and parts[0] == 'small':
        parts = parts[1:]
    elif parts and parts[0] == 'images':
        parts = parts[1:]
    if not parts:
        return None
    candidate = small_dir.joinpath(*parts).resolve()
    if not candidate.is_relative_to(small_dir.resolve()):
        return None
    return candidate if candidate.is_file() else None


def main():
    data_dir = find_data_directory()
    raw = data_dir / 'raw'
    metadata_dir = raw / 'metadata'
    small_dir = raw / 'small'
    processed_dir = data_dir / 'processed'

    mapping = load_mapping(metadata_dir)
    grouped = defaultdict(list)
    metadata_counts = defaultdict(int)
    path_counts = defaultdict(int)
    verified_counts = defaultdict(int)
    seen_image_ids = defaultdict(set)
    listing_count = 0
    sample_printed = False

    for item in read_listings(metadata_dir):
        listing_count += 1
        cls = get_type(item)
        if cls not in TARGETS:
            continue
        metadata_counts[cls] += 1
        image_id = str(item['main_image_id']).strip()
        rel = mapping.get(image_id)
        if rel is None:
            continue
        path = resolve_image(rel, small_dir)
        if path is None:
            continue
        path_counts[cls] += 1
        if not sample_printed:
            print('[sample] Image ID:', image_id, '| CSV path:', rel, '| file:', path)
            sample_printed = True
        if image_id in seen_image_ids[cls]:
            continue
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, ValueError):
            continue
        seen_image_ids[cls].add(image_id)
        verified_counts[cls] += 1
        grouped[cls].append({
            'path': path.relative_to(data_dir).as_posix(),
            'item_id': item.get('item_id'),
            'image_id': image_id,
            'class_name': cls,
        })

    print(f'[index] {listing_count:,} listings processed')
    rng = random.Random(42)
    selected = []
    insufficient = []
    for cls in TARGETS:
        rows = grouped[cls]
        rng.shuffle(rows)
        rows = rows[:400]
        print(f'[class] {cls}: metadata={metadata_counts[cls]}, existing_paths={path_counts[cls]}, '
              f'verified_unique={verified_counts[cls]}, selected={len(rows)}')
        if len(rows) < 20:
            insufficient.append(cls)
        selected.extend(rows)
    if insufficient:
        raise RuntimeError(
            'Fewer than 20 verified images for: ' + ', '.join(insufficient) +
            '. Check mapping CSV paths, the folder layout, and actual metadata; '
            'the script will not fabricate samples or labels.'
        )

    labels = {cls: index for index, cls in enumerate(TARGETS)}
    y = [labels[row['class_name']] for row in selected]
    train, test = train_test_split(selected, test_size=0.20, random_state=42, stratify=y)

    def encode(rows):
        return [{**row, 'label': labels[row['class_name']]} for row in rows]

    manifest = {
        'dataset': 'Amazon Berkeley Objects (ABO)',
        'source_url': BASE + 'index.html',
        'archive_urls': ARCHIVES,
        'license': 'CC BY 4.0; attribute Amazon.com and cite the ABO CVPR 2022 paper',
        'seed': 42,
        'classes': TARGETS,
        'class_to_index': labels,
        'requested_max_per_class': 400,
        'selected_total': len(selected),
        'train_count': len(train),
        'test_count': len(test),
        'class_counts': {cls: sum(row['class_name'] == cls for row in selected) for cls in TARGETS},
        'train': encode(train),
        'test': encode(test),
        'split_note': 'Stratified global test split is made before client partitioning.',
    }
    processed_dir.mkdir(parents=True, exist_ok=True)
    temp = processed_dir / 'manifest.json.tmp'
    temp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    temp.replace(processed_dir / 'manifest.json')
    (processed_dir / 'dataset_card.txt').write_text(
        json.dumps({key: manifest[key] for key in (
            'dataset', 'source_url', 'license', 'class_counts',
            'selected_total', 'train_count', 'test_count')}, indent=2),
        encoding='utf-8',
    )
    print(f'[done] Prepared {len(train)} train and {len(test)} test records: '
          f'{processed_dir / "manifest.json"}')


if __name__ == '__main__':
    main()
