from dataclasses import dataclass

@dataclass
class Config:
    model_name: str = "bert-base-uncased"
    dataset_name: str = "amazon_polarity"

    train_size: int = 2000
    test_size: int = 1000
    max_length: int = 128

    batch_size: int = 16
    epochs: int = 5
    learning_rate: float = 2e-5

    num_labels: int = 2
    num_warmup_steps: int = 0

    output_dir: str = "outputs"
    model_save_dir: str = "my_model"