from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, TrainingArguments, Trainer
import evaluate

#加载数据
dataset = load_dataset("imdb")

#tokenizer分词器
#万能分词器工厂，“bert：BERT基础版，uncased:不区分大小写”
#功能相当于翻译器，翻译成模型能读懂的数字
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


#分词 /  预处理函数
def preprocess(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

tokenized = dataset.map(preprocess, batched=True)


# HuggingFace Trainer 要求标签列名通常为“labels”
tokenized = tokenized.rename_column("label", "labels")

#转为 torch tensers
tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

#加载模型（分类头会被随机初始化，需要微调）
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels = 2)

#训练参数
training_args = TrainingArguments(
    output_dir = "bert-imdb",
    eval_strategy="epoch",
    per_device_train_batch_size = 16,
    per_device_eval_batch_size = 8,
    num_train_epochs=5,
    save_strategy = "epoch",
    save_total_limit = 1,
    logging_steps=100,
)

#加载准确率指标
metric = evaluate.load("accuracy")

#compute_metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return metric.compute(predictions=preds, references=labels)

#创建trainer
trainer = Trainer(
    model=model,
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=tokenized["train"].select(range(3000)),
    eval_dataset=tokenized["test"].select(range(1000)),
    tokenizer=tokenizer,
)

trainer.train()