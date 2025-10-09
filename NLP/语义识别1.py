from datasets import load_dataset
dataset = load_dataset("imdb")
for i in range(100):
    print(dataset["train"][i])