import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def save_plots(train_losses, test_accuracies, labels, preds, output_dir):

    os.makedirs(output_dir, exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=["Negative","Positive"],
                yticklabels=["Negative","Positive"])
    plt.savefig(f"{output_dir}/confusion_matrix.png")
    plt.close()

    # Loss
    plt.plot(train_losses, marker='o')
    plt.savefig(f"{output_dir}/training_plot.png")
    plt.close()

    # Accuracy
    plt.plot(test_accuracies, marker='o')
    plt.ylim(0,1)
    plt.savefig(f"{output_dir}/accuracy_plot.png")
    plt.close()