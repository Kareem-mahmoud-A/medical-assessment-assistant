"""Train the symptom -> condition model on DDXPlus and export it for the browser."""
import json, csv, ast
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import top_k_accuracy_score, f1_score, accuracy_score, log_loss

D = '/workspace/build/med/data/ddx'
A = '/workspace/build/med/artifacts'
MIN_PREV = 0.015

def parse_ev(s):
    out = set()
    if not s:
        return out
    try:
        toks = ast.literal_eval(s)
    except Exception:
        toks = []
    for tok in toks:
        out.add(str(tok).split('_@_')[0])
    return out

ev_meta = json.load(open(f'{D}/release_evidences.json'))
cond_meta = json.load(open(f'{D}/release_conditions.json'))

def load(split):
    X, y, ages, sexes, diffs, chief = [], [], [], [], [], []
    codes = None
    with open(f'{D}/{split}.csv', newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            ev = parse_ev(row['EVIDENCES'])
            y.append(row['PATHOLOGY'])
            ages.append(float(row['AGE']))
            sexes.append(1.0 if row['SEX'].strip().upper().startswith('M') else 0.0)
            diffs.append(row.get('DIFFERENTIAL_DIAGNOSIS', ''))
            chief.append(row.get('INITIAL_EVIDENCE', ''))
            X.append(ev)
    return X, y, np.array(ages), np.array(sexes), diffs, chief

Xtr_raw, ytr, age_tr, sex_tr, _, _ = load('validate')
Xte_raw, yte, age_te, sex_te, diff_te, _ = load('test')
conditions = sorted(set(ytr))
print('train', len(Xtr_raw), 'test', len(Xte_raw), 'conditions', len(conditions))

prev = {c: sum(1 for s in Xtr_raw if c in s) / len(Xtr_raw) for c in ev_meta}
features = [c for c in ev_meta if ev_meta[c].get('data_type') == 'B' and prev[c] >= MIN_PREV]
features.sort(key=lambda c: -prev[c])
print('features', len(features))

def matrix(raw, ages, sexes):
    M = np.zeros((len(raw), len(features) + 3), dtype=np.float32)
    for i, s in enumerate(raw):
        for j, c in enumerate(features):
            if c in s:
                M[i, j] = 1.0
    M[:, -3] = (ages - 50.0) / 20.0
    M[:, -2] = sexes
    M[:, -1] = 1.0
    return M

Xtr = matrix(Xtr_raw, age_tr, sex_tr)
Xte = matrix(Xte_raw, age_te, sex_te)
cidx = {c: i for i, c in enumerate(conditions)}
ytr_i = np.array([cidx[v] for v in ytr])
yte_i = np.array([cidx[v] for v in yte])

clf = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
clf.fit(Xtr, ytr_i)
proba = clf.predict_proba(Xte)
pred = proba.argmax(1)
metrics = {
    'dataset': 'DDXPlus (Tchango et al. 2022), CC BY 4.0',
    'train_rows': int(len(Xtr)), 'test_rows': int(len(Xte)),
    'conditions': len(conditions), 'features': len(features),
    'top1_accuracy': float(accuracy_score(yte_i, pred)),
    'top3_accuracy': float(top_k_accuracy_score(yte_i, proba, k=3, labels=list(range(len(conditions))))),
    'macro_f1': float(f1_score(yte_i, pred, average='macro')),
    'log_loss': float(log_loss(yte_i, proba, labels=list(range(len(conditions))))),
}
# how often the true condition is in the model's top 3, vs the dataset's own differential
in_top3 = float(np.mean([yte_i[i] in np.argsort(-proba[i])[:3] for i in range(len(yte_i))]))
ddx_top3 = 0
for i, d in enumerate(diff_te):
    try:
        lst = ast.literal_eval(d)
    except Exception:
        lst = []
    names = [x[0] for x in lst][:3]
    ddx_top3 += 1 if conditions[yte_i[i]] in names else 0
metrics['true_in_top3'] = in_top3
metrics['ddxplus_differential_top3'] = ddx_top3 / len(diff_te)
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, indent=1))
json.dump(metrics, open(A + '/metrics_symptoms.json', 'w'), indent=1)

model = {
    'dataset': metrics['dataset'],
    'conditions': conditions,
    'features': features,
    'weights': [[round(float(v), 6) for v in row] for row in clf.coef_],
    'bias': [round(float(v), 6) for v in clf.intercept_],
    'train_counts': {c: int((ytr_i == i).sum()) for i, c in enumerate(conditions)},
}
json.dump(model, open(A + '/symptom_model.json', 'w'))
json.dump([{'code': c, 'q_en': ev_meta[c].get('question_en', ''), 'prev': round(prev[c], 4),
            'antecedent': bool(ev_meta[c].get('is_antecedent'))} for c in features],
          open(A + '/features.json', 'w'), indent=1)
json.dump({k: {'name': v.get('cond-name-eng'), 'icd10': v.get('icd10-id')} for k, v in cond_meta.items()},
          open(A + '/conditions_meta.json', 'w'), indent=1)
print('exported', len(model['weights']), 'x', len(model['weights'][0]))
