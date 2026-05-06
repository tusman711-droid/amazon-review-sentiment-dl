from config import Config
from data import load_and_tokenize
from model import build_model
from train import train_one_epoch
from evaluate import evaluate
from utils import save_plots

import torch
from transformers import AutoTokenizer


def main():

    print("START")

    # CONFIG
    cfg = Config()

    # DEVICE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # TOKENIZER
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    # DATA
    train_loader, val_loader, test_loader = load_and_tokenize(cfg, tokenizer)

    # MODEL
    model, optimizer, scheduler = build_model(
        cfg, device, len(train_loader)
    )

    # TRACKING
    train_losses = []
    val_accuracies = []
    best_acc = float('-inf')
    best_epoch = 0

    patience = 2
    counter = 0

    # TRAIN LOOP
    for epoch in range(cfg.epochs):

        print(f"\nEpoch {epoch+1}")

        # TRAIN
        loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device
        )

        # VALIDATION
        val_acc, precision, recall, f1, preds, labels = evaluate(
            model, val_loader, device
        )

        train_losses.append(loss)
        val_accuracies.append(val_acc)

        print(f"Loss={loss:.4f}")
        print(f"Val Accuracy={val_acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")

        # EARLY STOPPING
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            counter = 0

            model.save_pretrained(cfg.model_save_dir)
            tokenizer.save_pretrained(cfg.model_save_dir)

        else:
            counter += 1

        if counter >= patience:
            print("Early stopping triggered")
            break

    # AFTER TRAINING
    print(f"\nBest model was at epoch {best_epoch} with validation accuracy {best_acc:.4f}")

    # SAVE PLOTS
    save_plots(train_losses, val_accuracies, labels, preds, cfg.output_dir)

    # FINAL TEST EVALUATION
    print("\nFinal evaluation on TEST set:")

    test_acc, precision, recall, f1, preds, labels = evaluate(
        model, test_loader, device
    )

    print(f"Test Accuracy={test_acc:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}")


if __name__ == "__main__":
    main()