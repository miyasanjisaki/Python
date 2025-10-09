from transformers import TrainingArguments, Trainer, training_args
import evaluate
from transformers import AutoModelForSequenceClassification
import torch

from NLP.语义识别预处理 import tokenized_dataset

print(torch.cuda.get_device_name(0))  # 第一块 GPU 名称
print(torch.cuda.is_available())   # True 表示可以用 CUDA
print(torch.cuda.device_count())   # 有多少块 GPU


args = TrainingArguments(
    output_dir = "bert-imdb",
    eval_strategy = "epoch",
    save_strategy = "epoch",
    save_total_limit = 1,
    per_device_train_batch_size = 16,
    per_device_eval_batch_size = 8,
    num_train_epochs = 5,
    logging_steps = 100,
)

model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

metric = evaluate.load("accuracy")
def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = preds.argmax(-1)
    return metric.compute(predictions=preds, references=labels)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_dataset["train"].select(range(2000)),
    eval_dataset = tokenized_dataset["test"].select(range(1000)),
    compute_metrics=compute_metrics,
)

trainer.train()