def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0

    for i, batch in enumerate(loader):

        if i % 10 == 0:
            print(f"Batch {i}")

        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["label"]
        )

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        optimizer.step()
        scheduler.step()

    return total_loss / len(loader)