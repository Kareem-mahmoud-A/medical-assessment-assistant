"""Train the two lab-pattern models and export them for the browser.

1. Coronary disease (UCI Heart Disease, Cleveland, CC BY 4.0): 303 patients,
   vitals + routine labs + ECG features -> presence of angiographic disease.
2. Advanced liver fibrosis (UCI Hepatitis C, Egyptian patients, CC BY 4.0):
   routine blood panel -> fibrosis stage >= 3.
"""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

A = '/workspace/build/med/artifacts'
out = {}

# ---------- heart ----------
cols = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal','num']
h = pd.read_csv('/workspace/build/med/data/heart+disease/processed.cleveland.data', names=cols, na_values='?').dropna()
y = (h['num'] > 0).astype(int).values
num_feats = ['age','trestbps','chol','thalach','oldpeak']
cat = {'sex': [0, 1], 'cp': [1, 2, 3, 4], 'fbs': [0, 1], 'restecg': [0, 1, 2], 'exang': [0, 1], 'slope': [1, 2, 3], 'ca': [0, 1, 2, 3], 'thal': [3, 6, 7]}
def design(df):
    M = [df[num_feats].values.astype(float)]
    for c, vals in cat.items():
        M.append(np.stack([(df[c].values == v).astype(float) for v in vals], axis=1))
    return np.hstack(M)
Xh = design(h)
means = Xh.mean(0); stds = Xh.std(0) + 1e-9
Xs = (Xh - means) / stds
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
cv = StratifiedKFold(5, shuffle=True, random_state=0)
ph = cross_val_predict(clf, Xh, y, cv=cv, method='predict_proba')[:, 1]
auc_h = roc_auc_score(y, ph)
clf.fit(Xh, y)
lr = clf[-1]
coef = lr.coef_[0] / stds  # back to raw-feature scale
inter = lr.intercept_[0] - float(np.sum(lr.coef_[0] * means / stds))
out['heart'] = {
    'dataset': 'UCI Heart Disease (Cleveland), CC BY 4.0', 'n': int(len(h)),
    'cv_auc': float(auc_h), 'cv_accuracy': float(accuracy_score(y, (ph >= 0.5).astype(int))),
    'numeric': num_feats,
    'categorical': {c: vals for c, vals in cat.items()},
    'coef_numeric': [round(float(v), 5) for v in coef[:len(num_feats)]],
    'intercept': round(inter, 5),
    'coef_categorical': {},
}
k = len(num_feats)
for c, vals in cat.items():
    out['heart']['coef_categorical'][c] = {str(v): round(float(coef[k + i]), 5) for i, v in enumerate(vals)}
    k += len(vals)
print('heart AUC', round(auc_h, 4), 'n', len(h))

# ---------- liver ----------
l = pd.read_csv('/workspace/build/med/data/hepatitis+c+virus+hcv+for+egyptian+patients/HCV-Egy-Data.csv')
l.columns = [c.strip() for c in l.columns]
stage_col = [c for c in l.columns if 'staging' in c.lower()][0]
labs = ['Age', 'Gender', 'BMI', 'WBC', 'RBC', 'HGB', 'Plat', 'AST 1', 'ALT 1']
Xl = l[labs].astype(float).values
yl = (l[stage_col] >= 3).astype(int).values
clf2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5, class_weight='balanced'))
pl = cross_val_predict(clf2, Xl, yl, cv=cv, method='predict_proba')[:, 1]
auc_l = roc_auc_score(yl, pl)
clf2.fit(Xl, yl)
lr2 = clf2[-1]
m2 = Xl.mean(0); s2 = Xl.std(0) + 1e-9
out['liver'] = {
    'dataset': 'UCI Hepatitis C Virus for Egyptian Patients, CC BY 4.0', 'n': int(len(l)),
    'cv_auc': float(auc_l), 'positive_rate': float(yl.mean()),
    'features': labs,
    'coef': [round(float(v), 5) for v in (lr2.coef_[0] / s2)],
    'intercept': round(float(lr2.intercept_[0] - np.sum(lr2.coef_[0] * m2 / s2)), 5),
}
print('liver AUC', round(auc_l, 4), 'n', len(l), 'pos rate', round(float(yl.mean()), 3))
json.dump(out, open(A + '/lab_models.json', 'w'), indent=1)
json.dump({'heart': out['heart']['cv_auc'], 'liver': out['liver']['cv_auc']}, open(A + '/metrics_labs.json', 'w'), indent=1)
