import torch
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW

def build_model(cfg, device, train_loader_len):

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=cfg.num_labels
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate)

    total_steps = train_loader_len * cfg.epochs

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg.num_warmup_steps,
        num_training_steps=total_steps
    )

    return model, optimizer, scheduler