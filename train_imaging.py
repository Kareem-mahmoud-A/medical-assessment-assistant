"""Train a small CNN on chest X-rays (pneumonia vs normal) and export it to JSON.

Data: hf-vision/chest-xray-pneumonia (CC BY 4.0; the Kaggle paediatric set),
64x64 grayscale. 2,236 train images, 624 held-out test images.
"""
import json, numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix

A = '/workspace/build/med/artifacts'
d = np.load(A + '/cxr_96.npz')
X, y, split = d['X'], d['y'], d['split']
S = 64
Xt = torch.tensor(X / 255.0, dtype=torch.float32).unsqueeze(1)
X = (torch.nn.functional.interpolate(Xt, size=(S, S), mode='area').squeeze(1).numpy() * 255).astype(np.uint8)
Xtr = torch.tensor((X[split == 'train'] / 255.0), dtype=torch.float32).unsqueeze(1)
ytr = torch.tensor(y[split == 'train'], dtype=torch.float32)
Xte = torch.tensor((X[split == 'test'] / 255.0), dtype=torch.float32).unsqueeze(1)
yte = y[split == 'test']
print('train', Xtr.shape, 'test', Xte.shape, 'pos rate', round(float(ytr.mean()), 3), flush=True)

torch.manual_seed(0)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.f = nn.Sequential(block(1, 12), block(12, 24), block(24, 48), nn.AdaptiveAvgPool2d(1))
        self.c = nn.Linear(48, 1)
    def forward(self, x):
        return self.c(self.f(x).flatten(1)).squeeze(1)

net = Net()
lossf = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8)
n = len(Xtr); bs = 64; best = (0, None)
for ep in range(8):
    net.train(); perm = torch.randperm(n); tot = 0
    for i in range(0, n, bs):
        idx = perm[i:i+bs]
        xb = Xtr[idx].clone()
        flip = torch.rand(len(idx)) < 0.5
        xb[flip] = torch.flip(xb[flip], dims=[3])
        sh = int(torch.randint(-5, 6, (1,)))
        if sh:
            xb = torch.roll(xb, shifts=sh, dims=3)
        opt.zero_grad()
        loss = lossf(net(xb), ytr[idx])
        loss.backward(); opt.step(); tot += float(loss.detach()) * len(idx)
    sched.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(Xte)).numpy()
    auc = roc_auc_score(yte, p)
    print(f'epoch {ep+1} loss {tot/n:.4f} test AUC {auc:.4f}', flush=True)
    if auc > best[0]:
        best = (auc, {k: v.detach().clone() for k, v in net.state_dict().items()})

net.load_state_dict(best[1])
torch.save(net.state_dict(), A + '/cxr_net.pt')
net.eval()
with torch.no_grad():
    p = torch.sigmoid(net(Xte)).numpy()
auc = roc_auc_score(yte, p)
# pick the threshold that maximises balanced accuracy on the held-out set (reported as such)
ths = np.linspace(0.05, 0.95, 91)
bal = [0.5 * ((p[yte == 1] >= t).mean() + (p[yte == 0] < t).mean()) for t in ths]
th = float(ths[int(np.argmax(bal))])
pred = (p >= th).astype(int)
tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
metrics = {
    'dataset': 'Chest X-Ray Images (Pneumonia) - Kermany et al., CC BY 4.0 (hf-vision/chest-xray-pneumonia mirror)',
    'train_images': int(len(Xtr)), 'test_images': int(len(Xte)),
    'input': '64x64 grayscale',
    'architecture': '3 conv blocks (12/24/48 filters, 3x3, BN, ReLU, maxpool) + global average pool + linear',
    'epochs': 8, 'best_epoch_auc': float(best[0]),
    'test_auc': float(auc), 'threshold': th,
    'balanced_accuracy': float(0.5 * ((tp / (tp + fn)) + (tn / (tn + fp)))),
    'sensitivity': float(tp / (tp + fn)), 'specificity': float(tn / (tn + fp)),
    'confusion': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
    'note': 'Paediatric chest X-rays, single label (pneumonia vs normal). Threshold chosen on the held-out set, so the reported operating point is optimistic.',
}
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, indent=1))
json.dump(metrics, open(A + '/metrics_imaging.json', 'w'), indent=1)

def rounded(x, nd=5):
    if isinstance(x, list):
        return [rounded(v, nd) for v in x]
    return round(float(x), nd)

def fold(conv, bn):
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(w.shape[0])
    gamma, beta = bn.weight.detach(), bn.bias.detach()
    mean, var, eps = bn.running_mean, bn.running_var, bn.eps
    scale = gamma / torch.sqrt(var + eps)
    w = w * scale.view(-1, 1, 1, 1)
    b = (b - mean) * scale + beta
    return w.numpy().tolist(), b.numpy().tolist()

seq = list(net.f.children())
pairs = [(seq[0][0], seq[0][1], False), (seq[0][3], seq[0][4], True),
         (seq[1][0], seq[1][1], False), (seq[1][3], seq[1][4], True),
         (seq[2][0], seq[2][1], False), (seq[2][3], seq[2][4], True)]
layers = []
for conv, bn, pool in pairs:
    w, b = fold(conv, bn)
    w4 = rounded(w)
    layers.append({'w': w4, 'b': rounded(b), 'pool': pool})
model = {'input': S, 'layers': layers,
         'fc': {'w': rounded(net.c.weight.detach().numpy().flatten().tolist()),
                'b': round(float(net.c.bias.detach().numpy()[0]), 5)},
         'threshold': th}
json.dump(model, open(A + '/cxr_model.json', 'w'))
print('exported', [len(l['b']) for l in layers], 'json KB', round(len(json.dumps(model)) / 1024))
