from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import evaluate

from NLP.imdb语义处理 import metric

dataset = load_dataset("imdb")


tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


def preprocess(example):
    return tokenizer(example["text"], padding="max_length", truncation=True)

tokenized = dataset.map(preprocess, batched=True)


tokenized = tokenized.rename_column("label", "labels")

model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")

training_args = TrainingArguments(
    output_dir="bert-imdb",
    eval_strategy="epoch",
    per_device_train_batch_size=32,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    save_strategy="epoch",
    save_total_limit=1,
    logging_steps=100,
)

metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return metric.compute(predictions=preds, references=labels)


trainer = Trainer(
    model=model,
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=tokenized["train"].select(range(3000)),
    eval_dataset=tokenized["text"].select(range(3000)),
    tokenizer=tokenizer,
)

trainer.train()
