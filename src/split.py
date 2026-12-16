"""Load the grouped public subset from data/public_subset_manifest.csv and append any own test photos.

Note: 64-bit perceptual-hash grouping (Hamming distance <= 6, connected components),
seed-42 group subsampling (45 per class), and GroupShuffleSplit (test_size=0.2, seed=42)
were originally run on the full public dataset to produce data/public_subset_manifest.csv.
"""
import re
import pandas as pd
from PIL import Image
from inventory import ROOT, CLASSES, MANIFEST


def group_hashes(hashes):
    # Connected components: even an indirect match must stay in the same split.
    parent = list(range(len(hashes)))

    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i

    for i, value in enumerate(hashes):
        for j in range(i):
            if (value ^ hashes[j]).bit_count() <= 6:
                parent[root(i)] = root(j)
    return [f'public-{root(i):04d}' for i in range(len(hashes))]


def main():
    table = ROOT / 'data/dataset.csv'
    manifest = pd.read_csv(MANIFEST).sort_values('new_path').reset_index(drop=True)
    df = pd.DataFrame({
        'filepath': manifest['new_path'],
        'source': 'public',
        'banana_id': manifest['banana_id'],
        'label': manifest['label'].astype(int),
        'label_name': manifest['label_name'],
        'split': manifest['split'],
    })
    assert set(df.loc[df.split == 'train', 'banana_id']).isdisjoint(
        df.loc[df.split == 'validation', 'banana_id']
    )
    own_dir = ROOT / 'data/own'
    if own_dir.is_dir():
        for path in sorted(own_dir.iterdir()):
            if path.name.startswith('.') or not path.is_file():
                continue
            match = re.fullmatch(r'([A-Z]+-([USR])\d+)_\d+\.(?:jpe?g|png|heic|heif)', path.name, re.I)
            if not match:
                print(f'Skipped unmatched own photo filename: {path.name}')
                continue
            try:
                with Image.open(path) as im:
                    im.load()
            except (OSError, ValueError) as error:
                print(f'Skipped unreadable own photo: {path.name}: {error}')
                continue
            label = 'USR'.index(match[2].upper())
            df.loc[len(df)] = dict(filepath=str(path.relative_to(ROOT)), source='own',
                                   banana_id=match[1].upper(), label=label,
                                   label_name=CLASSES[label][2], split='test')
    df.to_csv(table, index=False)
    print(df.groupby('split').banana_id.agg(['size', 'nunique']))
    print(pd.crosstab(df.split, df.label_name))


if __name__ == '__main__':
    main()