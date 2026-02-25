import pandas as pd
import torch
from datasets import Dataset , load_dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

df = pd.read_csv("Twitter_Data.csv")
df= df.rename(columns= {
    "clean_text":"text",
    "category":"label"
})
# Remove missing values
df = df.dropna(subset=["text"])

# Convert everything to string
df["text"] = df["text"].astype(str)

print(df.head())
df = df.dropna(subset= ["text","label"]).copy()
df["label"] = df["label"].astype(int)
df["label"] =df["label"].map({-1: 0,0: 1,1: 2})
df = df.dropna(subset=["label"]).copy()
df["label"]= df["label"].astype(int)


train_df, test_df = train_test_split(df, test_size=0.1, random_state=42,stratify=df["label"])

train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

#load bert tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
def tokenize(example):
    return tokenizer(
        example["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )
train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
test_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

from transformers import BertForSequenceClassification
model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=3
)
    
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)


from transformers import Trainer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted")
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "f1": f1}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

# Train model
trainer.train()

# Save model
trainer.save_model("bert-twitter-sentiment")
tokenizer.save_pretrained("bert-twitter-sentiment")

print("\nTraining completed!")

# -------- SENTIMENT TEST --------

# -------- SENTIMENT TEST --------

from transformers import pipeline

sentiment = pipeline("sentiment-analysis", model="bert-twitter-sentiment",tokenizer = "bert-twitter-sentiment")

text = "I love this movie!"
result = sentiment(text)

print("Text:", text)
print("Prediction:", result)


