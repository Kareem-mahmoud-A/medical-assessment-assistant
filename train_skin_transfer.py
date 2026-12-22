"""Skin lesion classifier on frozen ImageNet ResNet-18 features (PAD-UFES-20, 224px).
Patient-wise split: no patient appears in both train and test.
Compares against the from-scratch 96px CNN (6-class acc 36.5%, 3-class acc 62.4%)."""
import json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, recall_score
from sklearn.model_selection import GroupShuffleSplit

F = np.load("/tmp/pad_feat_all.npy"); M = np.load("/tmp/pad_meta.npz")
cls, pid = M["cls"], M["pid"]
rng = np.random.RandomState(0)
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0).split(F, cls, groups=pid))
sc = StandardScaler().fit(F[tr]); Xtr, Xte = sc.transform(F[tr]), sc.transform(F[te])
out = {"n_total": int(len(F)), "n_train": int(len(tr)), "n_test": int(len(te)),
       "n_patients": int(len(set(pid))), "feature": "ImageNet ResNet-18 avgpool 512-d, 224px frozen"}

def evaluate(ytr, yte, tag, names):
    clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced").fit(Xtr, ytr)
    p = clf.predict(Xte); prob = clf.predict_proba(Xte)
    d = {"accuracy": round(accuracy_score(yte, p), 4),
         "balanced_accuracy": round(balanced_accuracy_score(yte, p), 4),
         "macro_f1": round(f1_score(yte, p, average="macro"), 4)}
    try:
        d["auc_ovr_macro"] = round(roc_auc_score(yte, prob, multi_class="ovr", average="macro"), 4)
    except Exception: pass
    d["per_class_recall"] = {n: round(r, 3) for n, r in zip(names, recall_score(yte, p, average=None))}
    return d, clf, p, prob

# 6-class
names6 = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
d6, clf6, p6, prob6 = evaluate(cls[tr], cls[te], "6class", names6)
out["six_class"] = d6

# 3-class: malignant = BCC/SCC/MEL, pre-malignant = ACK, benign = NEV/SEK
mal = {"BCC", "SCC", "MEL"}; pre = {"ACK"}
y3 = np.array(["malignant" if c in mal else "pre-malignant" if c in pre else "benign" for c in cls])
names3 = ["benign", "malignant", "pre-malignant"]
d3, clf3, p3, prob3 = evaluate(y3[tr], y3[te], "3class", names3)
out["three_class"] = d3
out["three_class"]["malignant_recall"] = round(recall_score(y3[te], p3, labels=["malignant"], average="macro"), 3)
out["three_class"]["malignant_caught"] = f"{int(((p3=='malignant')&(y3[te]=='malignant')).sum())}/{int((y3[te]=='malignant').sum())}"
json.dump(out, open("/workspace/build/med/artifacts/metrics_skin_transfer.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
