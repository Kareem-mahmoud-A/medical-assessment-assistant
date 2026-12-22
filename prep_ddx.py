"""Prepare DDXPlus and train the symptom -> condition model.

DDXPlus (Tchango et al., 2022), CC BY 4.0. Synthetic patients generated from a
medical knowledge base: 49 pathologies, 223 evidences, coded with attributes.
We collapse each evidence to present/absent (ignoring the attribute value),
keep the binary questions that are frequent enough to be useful in a form,
and train a multinomial logistic regression.
"""
import json, csv, collections, ast
import numpy as np

D = '/workspace/build/med/data/ddx'
A = '/workspace/build/med/artifacts'

def load(split):
    rows = []
    with open(f'{D}/{split}.csv', newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows

def parse_ev(s):
    out = set()
    if not s:
        return out
    try:
        toks = ast.literal_eval(s)
    except Exception:
        toks = [t.strip().strip("'") for t in s.strip('[]').split(',') if t.strip()]
    for tok in toks:
        base = str(tok).split('_@_')[0]
        if base:
            out.add(base)
    return out

ev_meta = json.load(open(f'{D}/release_evidences.json'))
cond_meta = json.load(open(f'{D}/release_conditions.json'))

def build(rows):
    codes = sorted(ev_meta)
    idx = {c: i for i, c in enumerate(codes)}
    X = np.zeros((len(rows), len(codes)), dtype=np.float32)
    y = []
    diffs = []
    ages = []
    sexes = []
    for i, row in enumerate(rows):
        for c in parse_ev(row['EVIDENCES']):
            j = idx.get(c)
            if j is not None:
                X[i, j] = 1
        y.append(row['PATHOLOGY'])
        diffs.append(row.get('DIFFERENTIAL_DIAGNOSIS', ''))
        ages.append(float(row['AGE']))
        sexes.append(row['SEX'])
    return X, np.array(y), diffs, np.array(ages), np.array(sexes), codes

tr = load('validate')
te = load('test')
print('train rows', len(tr), 'test rows', len(te))
Xtr, ytr, _, agetr, sextr, codes = build(tr)
Xte, yte, diffs_te, agete, sexte, _ = build(te)
prev = Xtr.mean(0)
print('conditions', len(set(ytr)))
print('evidence prevalence: >=1%', int((prev >= 0.01).sum()), '>=0.3%', int((prev >= 0.003).sum()), '>=0.1%', int((prev >= 0.001).sum()))

# keep binary (yes/no) evidences that appear in at least 0.4% of patients
sel = [i for i, p in enumerate(prev) if p >= 0.004 and ev_meta[codes[i]].get('data_type') == 'B']
sel_codes = [codes[i] for i in sel]
print('kept evidences', len(sel_codes))

np.save(A + '/ddx_Xtr.npy', Xtr[:, sel])
np.save(A + '/ddx_Xte.npy', Xte[:, sel])
json.dump({'train_labels': list(ytr), 'test_labels': list(yte)}, open(A + '/ddx_labels.json', 'w'))
json.dump({'codes': sel_codes, 'ages_train': agetr.tolist()[:0], 'test_differentials': diffs_te},
          open(A + '/ddx_meta.json', 'w'))
np.save(A + '/ddx_age_tr.npy', agetr)
np.save(A + '/ddx_age_te.npy', agete)
json.dump({'sex_train': list(sextr), 'sex_test': list(sexte)}, open(A + '/ddx_sex.json', 'w'))

# report the English questions for the kept evidences, sorted by prevalence
rows = []
for i in sel:
    c = codes[i]
    m = ev_meta[c]
    rows.append((float(prev[i]), c, m.get('question_en', ''), m.get('is_antecedent', False)))
rows.sort(reverse=True)
with open(A + '/ddx_questions.json', 'w') as f:
    json.dump([{'code': c, 'prev': round(p, 4), 'q_en': q, 'antecedent': a} for p, c, q, a in rows], f, indent=1)
for p, c, q, a in rows[:40]:
    print(round(p, 3), c, 'ANTE' if a else '', q[:110])
