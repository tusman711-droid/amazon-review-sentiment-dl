# Amazon Review Sentiment Analysis (BERT)

Sentiment analysis project that uses Amazon reviews dataset in the form of an end-to-end deep learning pipeline with pre-trained model fine-tuned to classify sentiments into two classes: positive or negative.

##  Features

* Pre-trained model based on transformers architecture (BERT)
* Data preprocessing & tokenization
* Splitting dataset into train / validation / test
* Early stopping strategy against overfitting
* Model evaluation metrics: Accuracy, Precision, Recall & F1 score
* Training results visualization & confusion matrix

## Metrics

* Best Validation Accuracy: **95.5% (Epoch 3)**
* Test Accuracy: **89.7%**
* F1 Score: **0.897**

## Architecture

* Model architecture: `bert-base-uncased`
* Implementation: PyTorch & HuggingFace Transformers framework

##  Running Instructions

```bash
pip install -r requirements.txt
python main.py
```

##  Project Structure

* `data.py` → data loading & preprocessing
* `model.py` → model initialization
* `train.py` → model training
* `evaluate.py` → evaluation metrics
* `utils.py` → plotting utilities
* `main.py` → execution script

## Limitations

* Subsampling dataset
* Overfitting risk due to dataset size

## Future Work

* Training on full dataset
* Hyperparameters tuning
* Other models testing: RoBERTa, DistilBERT
