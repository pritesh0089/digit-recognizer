#!/usr/bin/env python3
from pathlib import Path
import subprocess, sys, os, json, glob

def h3(title):
    print("\n" + "="*len(title))
    print(title)
    print("="*len(title))

def ask(prompt, default=None):
    s = f"{prompt}{f' [{default}]' if default is not None else ''}: "
    out = input(s).strip()
    return out if out else (default if default is not None else "")

def ask_yes_no(prompt, default=True):
    d = "Y/n" if default else "y/N"
    while True:
        ans = input(f"{prompt} [{d}]: ").strip().lower()
        if not ans: return default
        if ans in ("y","yes"): return True
        if ans in ("n","no"):  return False
        print("  -> Please answer y or n.")

def ask_choice(prompt, choices, default=None):
    cs = "/".join(choices)
    while True:
        v = input(f"{prompt} ({cs}){f' [{default}]' if default else ''}: ").strip().lower()
        if not v and default: v = default
        if v in choices: return v
        print(f"  -> Choose one of: {cs}")

def ask_int(prompt, default):
    while True:
        v = input(f"{prompt} [{default}]: ").strip()
        if not v: return int(default)
        try: return int(v)
        except: print("  -> Enter an integer.")

def ask_float(prompt, default):
    while True:
        v = input(f"{prompt} [{default}]: ").strip()
        if not v: return float(default)
        try: return float(v)
        except: print("  -> Enter a number.")

def latest_run_dir(runs_dir: Path) -> str:
    if not runs_dir.exists(): return ""
    cand = sorted(runs_dir.glob("*-*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return str(cand[0]) if cand else ""

def run_cmd(cmd, cwd):
    h3("Running"); print("Command:\n  " + " ".join(f'\"{c}\"' if " " in c else c for c in cmd) + "\n")
    proc = subprocess.Popen(cmd, cwd=str(cwd))
    proc.wait()
    if proc.returncode != 0:
        print(f"\nExited with status: {proc.returncode}")
        sys.exit(proc.returncode)
    print("\nDone.")

def action_train(project_root: Path):
    print("Provide training settings.\n")
    data_csv   = ask("Path to train.csv")
    has_header = ask_yes_no("CSV has header row?", True)
    model      = ask_choice("Model", ["logreg","mlp","cnn"], "cnn")
    epochs     = ask_int("Epochs", 20 if model=="cnn" else 15)
    batch_size = ask_int("Batch size", 256)
    val_size   = ask_float("Validation fraction (0..0.5)", 0.1)
    lr         = ask_float("Learning rate", 0.004 if model=="cnn" else 0.001)
    wd         = ask_float("Weight decay", 0.0003 if model=="cnn" else 0.0)
    label_smooth = ask_float("Label smoothing", 0.0 if model=="cnn" else 0.0)
    warmup_ep  = ask_int("Warmup epochs (0 for none)", 0)
    use_aug    = ask_yes_no("Use data augmentation?", model=="cnn")
    ema        = ask_yes_no("Use EMA of weights?", model=="cnn")
    tta        = ask_yes_no("Use TTA at validation?", model=="cnn")

    h3("Summary")
    print(f"CSV: {data_csv}\nModel: {model}\nEpochs: {epochs}\nBatch: {batch_size}\nVal: {val_size}")
    print(f"LR: {lr} | WD: {wd} | LS: {label_smooth} | Warmup: {warmup_ep} | Aug: {use_aug} | EMA: {ema} | TTA: {tta}")
    if not ask_yes_no("\nProceed to training?", True): return

    cmd = [sys.executable, "-m", "src.train",
           "--data_csv", data_csv,
           "--model", model,
           "--epochs", str(epochs),
           "--batch_size", str(batch_size),
           "--val_size", str(val_size),
           "--lr", str(lr),
           "--weight_decay", str(wd),
           "--label_smoothing", str(label_smooth),
           "--warmup_epochs", str(warmup_ep)]
    if not has_header: cmd.append("--no_header")
    if model=="cnn":
        if use_aug: cmd.append("--use_aug")
        if not ema: cmd.append("--no_ema")
        if tta: cmd.append("--tta")
    run_cmd(cmd, cwd=project_root)

def action_make_submission(project_root: Path):
    print("Create a Kaggle submission from a trained run.\n")
    runs_dir = project_root / "runs"
    default_run = latest_run_dir(runs_dir)
    run_dir   = ask("Path to run_dir (folder with best.pt)", default_run)
    test_csv  = ask("Path to Kaggle test.csv")
    out_csv   = ask("Output CSV path", "submission.csv")
    model     = ask_choice("Model used for this run", ["cnn","mlp","logreg"], "cnn")
    tta       = ask_yes_no("Use TTA? (slightly slower, tiny boost)", True)
    header    = ask_yes_no("Does test.csv have a header row?", True)

    cmd = [sys.executable, "-m", "src.make_submission",
           "--run_dir", run_dir,
           "--test_csv", test_csv,
           "--out_csv", out_csv,
           "--model", model]
    if tta: cmd.append("--tta")
    if not header: cmd.append("--no_header")
    run_cmd(cmd, cwd=project_root)

def action_predict_image(project_root: Path):
    print("Predict a single PNG/JPG image.\n")
    runs_dir = project_root / "runs"
    run_dir = ask("Path to run_dir", latest_run_dir(runs_dir))
    image   = ask("Path to image (PNG/JPG)")
    model   = ask_choice("Model", ["cnn","mlp","logreg"], "cnn")
    tta     = ask_yes_no("Use TTA?", True)
    cmd = [sys.executable, "-m", "src.predict",
           "--run_dir", run_dir, "--image", image, "--model", model]
    if tta: cmd.append("--tta")
    run_cmd(cmd, cwd=project_root)

def action_export(project_root: Path):
    print("Export the trained model (TorchScript / ONNX).\n")
    runs_dir = project_root / "runs"
    run_dir = ask("Path to run_dir", latest_run_dir(runs_dir))
    out_dir = ask("Output folder", "exports")
    model   = ask_choice("Model", ["cnn","mlp","logreg"], "cnn")
    opset   = ask_int("ONNX opset version", 17)
    cmd = [sys.executable, "-m", "src.export",
           "--run_dir", run_dir, "--out_dir", out_dir, "--model", model, "--onnx_opset", str(opset)]
    run_cmd(cmd, cwd=project_root)

def main():
    h3("Digit Classifier — Wizard Pro")
    project_root = Path(__file__).resolve().parents[1]
    while True:
        print("\nChoose an action:")
        print("  1) Train a model")
        print("  2) Make Kaggle submission (test.csv → submission.csv)")
        print("  3) Predict a single image")
        print("  4) Export model (TorchScript / ONNX)")
        print("  5) Exit")
        choice = input("Enter 1-5: ").strip()
        if choice == "1": action_train(project_root)
        elif choice == "2": action_make_submission(project_root)
        elif choice == "3": action_predict_image(project_root)
        elif choice == "4": action_export(project_root)
        elif choice == "5": print("Bye!"); break
        else: print("  -> Invalid choice.")

if __name__ == "__main__":
    main()
