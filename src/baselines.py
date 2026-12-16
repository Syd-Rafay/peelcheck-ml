"""Extract foreground features and fit two models using training groups only."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from preprocess import ROOT, prepare

NAMES = [f'{channel}_{stat}' for stat in ('mean', 'std') for channel in 'RGBHSV'] + ['dark_fraction']


def features(path, wb):
    image, mask = prepare(path, wb)
    pixels = np.column_stack((np.asarray(image)[mask], np.asarray(image.convert('HSV'))[mask]))
    return np.r_[pixels.mean(axis=0), pixels.std(axis=0), (pixels[:, 5] < 80).mean()]


def fit_models(data, wb, save):
    suffix = '_wb' if wb else ''
    columns = [name + suffix for name in NAMES]
    data[columns] = np.array([features(ROOT / path, wb) for path in data.filepath])
    train = data.query("source == 'public' and split == 'train'")
    for name, model, grid in [
        ('svm', SVC(), {'svc__C': [1, 10]}),
        ('forest', RandomForestClassifier(n_estimators=80, random_state=42),
         {'randomforestclassifier__max_depth': [5, None]}),
    ]:
        search = GridSearchCV(make_pipeline(StandardScaler(), model), grid, cv=GroupKFold(3),
                              scoring='accuracy', error_score='raise')
        search.fit(train[columns], train.label, groups=train.banana_id)
        print(name, suffix, search.best_params_, search.best_score_)
        if save:
            joblib.dump(search.best_estimator_, ROOT / f'outputs/models/{name}{suffix}.joblib')


if __name__ == '__main__':
    data = pd.read_csv(ROOT / 'data/dataset.csv')
    small = data.query("split == 'train'").drop_duplicates('banana_id').groupby('label').head(8).copy()
    fit_models(small, False, False)
    for wb in [False, True]:
        fit_models(data, wb, True)
    data.to_csv(ROOT / 'data/dataset.csv', index=False)