from transformers import TrainingArguments, Trainer, training_args
import evaluate
from transformers import AutoModelForSequenceClassification

from NLP.语义识别预处理 import tokenizer_dataset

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

model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels = 2)

metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = preds.argmax(-1)
    return metric.compute(predicition=preds, references=labels)

trainer = Trainer(
    model=model,
    args=args,
    train_datset=tokenizer_dataset["train"].select(range[3000]),
    eval_dataset=tokenized_dataset["test"].select(range[1000]),
    compute_metrics=compute_metrics,
)

trainer.train()