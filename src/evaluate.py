"""Report each held-out split separately, including every class even when absent."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from baselines import NAMES
from cnn import ROOT, network, encode
from inventory import CLASSES


def main():
    torch.set_num_threads(2)
    data = pd.read_csv(ROOT / 'data/dataset.csv')
    names = [c[2] for c in CLASSES]
    summary, details, predictions = [], [], []
    for split, source in [('validation', 'public'), ('test', 'own')]:
        rows = data[(data.split == split) & (data.source == source)]
        if rows.empty:
            print(f'{source} {split}: UNVERIFIED (no images)')
            continue
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for wb in (False, True):
            suffix = '_wb' if wb else ''
            for col, name in enumerate(['svm', 'forest', 'cnn']):
                path = ROOT / f'outputs/models/{name}{suffix}'
                if name == 'cnn':
                    model = network()
                    model.load_state_dict(torch.load(path.with_suffix('.pt'), weights_only=True))
                    with torch.no_grad():
                        pred = model.classifier(encode(model, rows, wb)).argmax(1).numpy()
                else:
                    model = joblib.load(path.with_suffix('.joblib'))
                    pred = model.predict(rows[[key + suffix for key in NAMES]])
                report = classification_report(rows.label, pred, labels=[0,1,2], target_names=names,
                                               output_dict=True, zero_division=0)
                info = dict(split=split, model=name, white_balance=wb)
                summary.append(dict(**info, images=len(rows), accuracy=accuracy_score(rows.label, pred),
                                    macro_f1=report['macro avg']['f1-score']))
                for label in names:
                    details.append(dict(**info, label=label, **report[label]))
                for row, guess in zip(rows.itertuples(), pred):
                    predictions.append(dict(**info, filepath=row.filepath, actual=row.label, predicted=guess))
                ax = axes[int(wb), col]
                ConfusionMatrixDisplay.from_predictions(rows.label, pred, labels=[0,1,2],
                    display_labels=names, ax=ax, cmap='Blues', colorbar=False)
                ax.set_title(f'{name}, WB {wb}')
        fig.tight_layout()
        fig.savefig(ROOT / f'outputs/figures/confusion_{split}.png')
        plt.close(fig)
    for filename, records in [('comparison', summary), ('per_class', details), ('predictions', predictions)]:
        pd.DataFrame(records).to_csv(ROOT / f'outputs/{filename}.csv', index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == '__main__':
    main()