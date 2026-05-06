from datasets import load_dataset
from torch.utils.data import DataLoader

def load_and_tokenize(cfg, tokenizer):

    dataset = load_dataset(cfg.dataset_name)

    train_data = dataset["train"].select(range(cfg.train_size))
    test_data = dataset["test"].select(range(cfg.test_size))

    #  : split train → train + validation
    split = train_data.train_test_split(test_size=0.1)

    train_data = split["train"]
    val_data = split["test"]

    print("TRAIN SIZE:", len(train_data))
    print("VAL SIZE:", len(val_data))
    print("TEST SIZE:", len(test_data))

    def tokenize_function(example):
        return tokenizer(
            example["content"],
            padding=True,
            truncation=True,
            max_length=cfg.max_length
        )

    train_data = train_data.map(tokenize_function, batched=True)
    val_data = val_data.map(tokenize_function, batched=True)
    test_data = test_data.map(tokenize_function, batched=True)

    cols = ["input_ids", "attention_mask", "label"]

    train_data.set_format(type="torch", columns=cols)
    val_data.set_format(type="torch", columns=cols)
    test_data.set_format(type="torch", columns=cols)

    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=cfg.batch_size)
    test_loader = DataLoader(test_data, batch_size=cfg.batch_size)

    return train_loader, val_loader, test_loader