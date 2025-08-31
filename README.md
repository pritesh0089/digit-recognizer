# Digit Classifier — Logistic Regression/MLP/CNN 
Quickstart for CSV MNIST-like digits with logistic regression, MLP, and DigitRes-Small CNN.

## Install
```
pip install -r requirements.txt
```

## Run (CNN)
```
python -m src.train --data_csv /path/to/train.csv --model cnn --epochs 40 --batch_size 256 --use_aug --tta
```

## Wizard
```
python -m src.wizard
```
