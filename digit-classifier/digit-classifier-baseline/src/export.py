import argparse, os, torch
from src.models import DigitResSmall, MLP2x512, LogisticRegression

def load_model(run_dir: str, model_name: str, device):
    model = DigitResSmall() if model_name=="cnn" else (MLP2x512() if model_name=="mlp" else LogisticRegression())
    state = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
    model.load_state_dict(state); model.to(device).eval()
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_dir", default="exports")
    ap.add_argument("--model", default="cnn", choices=["cnn","mlp","logreg"])
    ap.add_argument("--onnx_opset", type=int, default=17)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.run_dir, args.model, device)

    ex = torch.randn(1,1,28,28, device=device)

    ts_path = os.path.join(args.out_dir, f"{args.model}.ts.pt")
    traced = torch.jit.trace(model, ex); traced.save(ts_path)
    print(f"Saved TorchScript: {ts_path}")

    onnx_path = os.path.join(args.out_dir, f"{args.model}.onnx")
    torch.onnx.export(model, ex, onnx_path, input_names=["input"], output_names=["logits"],
                      opset_version=args.onnx_opset, dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    print(f"Saved ONNX: {onnx_path}")

if __name__ == "__main__":
    main()
