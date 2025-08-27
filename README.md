# BERT Sentiment Analysis (IMDB) — PyTorch + Transformers

An end-to-end BERT fine-tuning workflow for binary sentiment classification on the IMDB movie reviews dataset. Implemented in a single Jupyter Notebook with clear steps from data preparation to training, evaluation, visualization, and inference. Includes an optional contrastive learning pretraining stage to improve the encoder before classification fine-tuning.

## Features
- Hugging Face Datasets: automatic download of IMDB and cached loading
- Data processing: merge and split into train/val/test (8:1:1) and save as TSV
- Custom Dataset + DataLoader with BERT tokenization
- BertClassifier: BERT backbone + dropout + linear classification head
- Training loop with tqdm, CrossEntropyLoss, and sklearn metrics (acc, F1, recall, precision)
- Validation via `evaluate()` and learning curves (loss/acc/F1/recall/precision)
- Inference utilities: `predict_one()` and batch `predict()` with TSV export
- Apple Silicon (MPS) support for faster training on macOS
- Contrastive learning encoder pretraining (optional) + enhanced classifier

## Project structure
```
Bert_Sentiment_Analysis/
├─ BERt.ipynb              # Main notebook with all steps
├─ train.tsv               # Saved training split (generated)
├─ val.tsv                 # Saved validation split (generated)
├─ test.tsv                # Saved test split (generated)
├─ bert.pt                 # Saved fine-tuned BERT weights (generated)
├─ contrastive_pretrained.pt  # Saved contrastive encoder (optional, generated)
├─ enhanced_bert.pt        # Classifier using contrastive encoder (optional, generated)
├─ result.tsv              # Test predictions from baseline model (generated)
└─ enhanced_result.tsv     # Test predictions from enhanced model (generated)
```

## Environment
- Python: 3.9–3.11
- macOS with Apple Silicon (MPS) or CPU. CUDA not required on Mac.

Install core packages:
```
pip install torch torchvision torchaudio
pip install transformers datasets scikit-learn matplotlib tqdm
```
Notes for macOS/MPS:
- The notebook auto-selects `mps` if available: `torch.device("mps")`
- If you see MPS fallback warnings, PyTorch will transparently run those ops on CPU

## How to run
1) Open `BERt.ipynb` in VS Code (or Jupyter) and Run All
2) Major sections inside the notebook:
   - Load IMDB via `datasets.load_dataset("imdb")`
   - Merge and split then save `train.tsv`, `val.tsv`, `test.tsv`
   - Build `CustomDataset` and `DataLoader`
   - Initialize `BertClassifier` and optimizer
   - Train for several epochs with progress bars
   - Validate each epoch, track metrics, and save `bert.pt`
   - Plot learning curves
   - Run inference on single sentence or batch test set (`result.tsv`)

## Key notebook parameters (baseline)
```python
parameters = {
    "num_class": 2,
    "config": "bert-base-uncased",
    "learning_rate": 1e-4,
    "epochs": 3,
    "max_len": 512,
    "batch_size": 16,
    "dropout": 0.1,
}
```
You can safely tweak them (e.g., `learning_rate=2e-5`, `max_len=256`, `dropout=0.2`) to stabilize early training.

## Training and evaluation
- The training loop logs loss and metrics per epoch
- `evaluate(model, val_loader, device)` computes acc/F1/recall/precision on validation
- Learning curves are plotted via `draw_pics(record, ...)`

Tip: If validation lags training (overfitting), consider lower LR, increase dropout, use AdamW+weight decay, add warmup and gradient clipping, or freeze some BERT layers for the first epoch.

## Inference
- Single sentence:
```python
probs, pred = predict_one("This movie doesn't attract me", model)
```
- Batch (DataLoader-based):
```python
total_probs, total_pred = predict(test_loader, model)
```
Exports `result.tsv` with predictions.

## Contrastive learning (optional)
The notebook includes a supervised contrastive pretraining stage:
- `ContrastiveBertEncoder`: derives sentence embeddings from CLS
- `contrastive_loss`: supervised contrastive loss (with optional hard negatives and class weights)
- Train encoder with labels as supervision, then attach a classification head:
  - Save encoder as `contrastive_pretrained.pt`
  - Fine-tune `ContrastiveFineTunedClassifier` and save `enhanced_bert.pt`
- Visualization provided for contrastive loss and similarity trends

This can improve representation quality and often yields faster convergence and better validation metrics.

## Troubleshooting
- RuntimeError: "Placeholder storage has not been allocated on MPS device!"
  - Ensure both model and tensors are on the same device. In the notebook, prediction uses `mps` when available.
- Slow/Out-of-memory
  - Reduce `max_len` to 256 or 192, lower `batch_size`, or sample fewer rows for quick tests
- Unstable metrics in the first epoch
  - Lower LR (e.g., `2e-5`), use AdamW with weight decay (`1e-2`), enable gradient clipping

## References
- BERT: Devlin et al., 2018 — https://github.com/google-research/bert
- Hugging Face Transformers — https://huggingface.co/docs/transformers
- IMDB Dataset — https://ai.stanford.edu/~amaas/data/sentiment/
- Supervised Contrastive Learning: Khosla et al., 2020
- SimCSE: Gao et al., 2021

---
For coursework: The notebook completes TODO1–7 (prediction helpers, data processing, tokenizer, model, training loop, single-sentence prediction) and adds an optional contrastive encoder pretraining section for extra credit or exploration.
