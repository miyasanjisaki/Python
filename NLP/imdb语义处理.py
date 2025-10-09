from transformers import TrainingArguments, Trainer, training_args  #配置模型训练参数，和调用预训练模型
import evaluate #计算评估指标
from transformers import AutoModelForSequenceClassification  #自动加载用于分类的模型（BERT）
import torch #调用torch

from NLP.语义识别预处理 import tokenized_dataset  #调用训练集和测试集

print(torch.cuda.get_device_name(0))  # 第一块 GPU 名称
print(torch.cuda.is_available())   # True 表示可以用 CUDA
print(torch.cuda.device_count())   # 有多少块 GPU


args = TrainingArguments(
    output_dir = "bert-imdb",#模型保存路径
    eval_strategy = "epoch",#测试集策略：什么时候测试
    save_strategy = "epoch",#保存策略：一轮存一次
    save_total_limit = 1,#保存最新的模型，避免重复
    per_device_train_batch_size = 16,#训练的batch，一次多少条数据
    per_device_eval_batch_size = 8,#测试的batch
    num_train_epochs = 5,#一共训练多少轮
    logging_steps = 100,#多少步输出一次日志
)

model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
#使用预训练BERT模型，是一个二分类模型

metric = evaluate.load("accuracy")
#加载准确率预测方法
def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = preds.argmax(-1)  #取预测最大概率的类别
    return metric.compute(predictions=preds, references=labels)    #自动在Trainer中调用，测试集评估准确率

trainer = Trainer(    #作用：封装训练逻辑
    model=model,  #调用模型
    args=args,
    train_dataset=tokenized_dataset["train"].select(range(3000)),  #训练数据
    eval_dataset = tokenized_dataset["test"].select(range(1000)),   #测试数据
    compute_metrics=compute_metrics,   #验证时用的指标
)

trainer.train()