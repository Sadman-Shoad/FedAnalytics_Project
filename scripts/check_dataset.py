"""Fast check: a local manifest exists and all records can resolve on this PC."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MANIFEST = DATA / 'processed' / 'manifest.json'


def resolve(value):
    original = str(value).replace('\\', '/')
    parts = original.split('/')
    for i in range(len(parts) - 2):
        if parts[i:i+2] == ['raw', 'small']:
            tail = parts[i+2:]
            if tail and all(x not in ('', '.', '..') for x in tail):
                return DATA / 'raw' / 'small' / Path(*tail)
    p = Path(original)
    if not p.is_absolute() and ':' not in original and '..' not in p.parts:
        return DATA / p
    return None


def main():
    if not MANIFEST.is_file():
        print('[dataset] No manifest found; preparation required.')
        return 1
    try:
        m = json.loads(MANIFEST.read_text(encoding='utf-8'))
        rows = m.get('train', []) + m.get('test', [])
        if not rows:
            raise ValueError('Empty train/test records')
        for record in rows:
            p = resolve(record.get('path', ''))
            if p is None or not p.is_file():
                raise FileNotFoundError(str(record.get('path')))
        print(f'[dataset] Verified {len(rows)} local images; existing manifest is portable.')
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f'[dataset] Rebuild needed: {exc}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
