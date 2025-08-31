import argparse, os, json
import torch, numpy as np
from PIL import Image
import torchvision.transforms as T
from src.models import DigitResSmall, MLP2x512, LogisticRegression
from src.utils import device_auto

def load_model(run_dir: str, model_name: str, device):
    model = DigitResSmall() if model_name=="cnn" else (MLP2x512() if model_name=="mlp" else LogisticRegression())
    state = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
    model.load_state_dict(state); model.to(device).eval()
    with open(os.path.join(run_dir, "mean_std.json")) as f: ms = json.load(f)
    return model, float(ms["mean"]), float(ms["std"])

def preprocess_image(path: str, mean: float, std: float):
    img = Image.open(path).convert("L").resize((28,28))
    x = T.ToTensor()(img)
    x = (x - mean) / (std + 1e-8)
    return x

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="cnn", choices=["cnn","mlp","logreg"])
    ap.add_argument("--tta", action="store_true")
    args = ap.parse_args()

    device = device_auto()
    model, mean, std = load_model(args.run_dir, args.model, device)
    x = preprocess_image(args.image, mean, std).unsqueeze(0).to(device)
    if args.tta:
        angles = [-10,-5,0,5,10]
        logits = sum(model(T.functional.rotate(x, a)) for a in angles) / 5.0
    else:
        logits = model(x)
    probs = torch.softmax(logits, 1)[0].cpu().numpy()
    pred = int(np.argmax(probs))
    print({"pred": pred, "probs": [float(p) for p in probs]})

if __name__ == "__main__":
    main()
