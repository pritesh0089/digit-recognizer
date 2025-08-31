import argparse, os, json, numpy as np, torch, pandas as pd, torchvision.transforms as T
from torch.utils.data import DataLoader
from src.models import DigitResSmall, MLP2x512, LogisticRegression
from src.data import TestCsvDataset, MeanStd
from src.utils import device_auto

def load_model(run_dir: str, model_name: str, device):
    model = DigitResSmall() if model_name=="cnn" else (MLP2x512() if model_name=="mlp" else LogisticRegression())
    state = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
    model.load_state_dict(state); model.to(device).eval()
    with open(os.path.join(run_dir, "mean_std.json")) as f: ms = json.load(f)
    return model, MeanStd(float(ms["mean"]), float(ms["std"]))

@torch.no_grad()
def predict_loader(model, loader, device, tta=False):
    preds = []
    for x in loader:
        x = x.to(device)
        if tta:
            angles = [-10,-5,0,5,10]
            logits = sum(model(T.functional.rotate(x, a, interpolation=T.InterpolationMode.BILINEAR)) for a in angles) / 5.0
        else:
            logits = model(x)
        preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds, 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--out_csv", default="submission.csv")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--model", default="cnn", choices=["cnn","mlp","logreg"])
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--no_header", action="store_true")
    args = ap.parse_args()

    device = device_auto()
    model, mean_std = load_model(args.run_dir, args.model, device)

    header = 'none' if args.no_header else 'infer'
    ds = TestCsvDataset(args.test_csv, mean_std=mean_std, header=header)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    yhat = predict_loader(model, loader, device, tta=args.tta)
    df = pd.DataFrame({"ImageId": np.arange(1, len(yhat)+1), "Label": yhat})
    df.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} with {len(yhat)} predictions.")

if __name__ == "__main__":
    main()
