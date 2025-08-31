import argparse, os, json
from datetime import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import torchvision.transforms as T
import torch.nn.functional as F

from src.data import DigitsCsvDataset, compute_mean_std
from src.models import LogisticRegression, MLP2x512, DigitResSmall
from src.utils import set_seed, device_auto

def plot_confusion_matrix(cm, classes, out_path):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(6,6)); ax = fig.add_subplot(111)
    im = ax.imshow(cm, interpolation='nearest'); ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           ylabel='True label', xlabel='Predicted label')
    import numpy as np
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout(); fig.savefig(out_path, bbox_inches='tight'); plt.close(fig)

def build_model(name: str):
    name = name.lower()
    if name == "logreg": return LogisticRegression()
    if name == "mlp":    return MLP2x512()
    if name == "cnn":    return DigitResSmall()
    raise ValueError(f"Unknown model '{name}'")

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay; self.shadow = {n: p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
    def update(self, model):
        for n,p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = (1.0 - self.decay) * p.detach() + self.shadow[n] * self.decay
    def apply_to(self, model):
        self.backup = {}
        for n,p in model.named_parameters():
            if p.requires_grad:
                self.backup[n] = p.detach().clone()
                p.data.copy_(self.shadow[n].data)
    def restore(self, model):
        for n,p in model.named_parameters():
            if p.requires_grad:
                p.data.copy_(self.backup[n].data)
        self.backup = {}

def get_warmup_cosine_schedule(optimizer, warmup_steps, total_steps, min_lr_ratio=0.03):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        import numpy as np
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return min_lr_ratio + (1 - min_lr_ratio) * cosine
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def train_one_epoch(model, loader, criterion, optimizer, device, ema=None):
    model.train(); running=0.0; n=0
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x); loss = criterion(logits, y)
        loss.backward(); optimizer.step()
        if ema is not None: ema.update(model)
        running += loss.item() * x.size(0); n += x.size(0)
    return running / max(1,n)

@torch.no_grad()
def evaluate(model, loader, device, tta=False):
    model.eval(); all_logits=[]; all_targets=[]
    import torchvision.transforms as T
    for x,y in loader:
        x = x.to(device)
        if tta:
            angles = [-10,-5,0,5,10]
            logits = sum(model(T.functional.rotate(x, a, interpolation=T.InterpolationMode.BILINEAR)) for a in angles) / 5.0
        else:
            logits = model(x)
        all_logits.append(logits.cpu()); all_targets.append(y)
    import torch, numpy as np
    logits = torch.cat(all_logits, 0); targets = torch.cat(all_targets, 0).numpy()
    preds = logits.argmax(1).numpy()
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
    acc = accuracy_score(targets, preds)
    cm  = confusion_matrix(targets, preds, labels=list(range(10)))
    rep = classification_report(targets, preds, labels=list(range(10)), output_dict=True, zero_division=0)
    return acc, cm, rep

def main():
    import argparse, pandas as pd, os, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_csv", required=True)
    ap.add_argument("--no_header", action="store_true")
    ap.add_argument("--val_size", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--model", default="cnn", choices=["logreg","mlp","cnn"])
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--warmup_epochs", type=int, default=0)
    ap.add_argument("--use_aug", action="store_true")
    ap.add_argument("--no_ema", action="store_true")
    ap.add_argument("--tta", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed); device = device_auto()

    header = 'none' if args.no_header else 'infer'
    hdr = None if header == 'none' else 'infer'
    df = pd.read_csv(args.data_csv, header=hdr, usecols=[0])
    y_all = df.iloc[:,0].astype('int64').values
    idx_all = np.arange(len(y_all))
    tr_idx, va_idx, ytr, yva = train_test_split(idx_all, y_all, test_size=args.val_size, random_state=args.seed, stratify=y_all)

    mean_std = compute_mean_std(args.data_csv, tr_idx, header=header)

    train_transform = None
    if args.use_aug or args.model == "cnn":
        train_transform = T.Compose([
            T.RandomAffine(degrees=15, translate=(0.07,0.07), scale=(0.9,1.1), shear=10, interpolation=T.InterpolationMode.BILINEAR),
            T.RandomErasing(p=0.1, scale=(0.02,0.04), ratio=(0.3,3.3), value=0.0, inplace=True),
        ])

    ds_tr = DigitsCsvDataset(args.data_csv, indices=tr_idx, mean_std=mean_std, header=header, transform=train_transform)
    ds_va = DigitsCsvDataset(args.data_csv, indices=va_idx, mean_std=mean_std, header=header, transform=None)

    num_workers = 2
    tr_loader = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    va_loader = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    model = build_model(args.model).to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing if args.model!="logreg" else 0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay) if args.model=="cnn" else torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, len(tr_loader))
    total_steps  = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    scheduler = get_warmup_cosine_schedule(optimizer, warmup_steps, total_steps)

    ema = None if args.no_ema else EMA(model, decay=0.999)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join("runs", f"{stamp}-{args.model}"); os.makedirs(run_dir, exist_ok=True)

    config = vars(args).copy()
    config.update({"device": str(device), "train_size": len(ds_tr), "val_size": len(ds_va), "mean": mean_std.mean, "std": mean_std.std, "steps_per_epoch": steps_per_epoch})
    with open(os.path.join(run_dir, "config.json"), "w") as f: json.dump(config, f, indent=2)

    best = 0.0
    for epoch in range(1, args.epochs+1):
        tr_loss = train_one_epoch(model, tr_loader, criterion, optimizer, device, ema=ema)
        scheduler.step()
        if ema is not None: ema.apply_to(model)
        acc, cm, rep = evaluate(model, va_loader, device, tta=args.tta if args.model=="cnn" else False)
        if ema is not None: ema.restore(model)
        print(f"Epoch {epoch:03d}/{args.epochs} | train loss {tr_loss:.4f} | val acc {acc*100:.2f}%")
        if acc > best:
            best = acc
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
    # final eval
    if ema is not None: ema.apply_to(model)
    acc, cm, rep = evaluate(model, va_loader, device, tta=args.tta if args.model=="cnn" else False)
    if ema is not None: ema.restore(model)

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump({"val_accuracy": acc, "per_class_accuracy": {str(k): v["recall"] for k, v in rep.items() if k.isdigit()}}, f, indent=2)
    plot_confusion_matrix(cm, list(range(10)), os.path.join(run_dir, "confusion_matrix.png"))
    with open(os.path.join(run_dir, "mean_std.json"), "w") as f: json.dump({"mean": mean_std.mean, "std": mean_std.std}, f, indent=2)

    print(f"Done. Artifacts in: {run_dir}")
    print(f"Best val accuracy observed: {best*100:.2f}%")

if __name__ == "__main__":
    main()
