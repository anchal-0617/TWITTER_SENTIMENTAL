import pandas as pd
df =  pd.read_csv("Twitter_data.csv")
df.dropna(inplace = True)
df['category'] = df['category'].astype(int)
texts = df['clean_text'].tolist()
# Deterministic label order: negative(-1), neutral(0), positive(1) -> 0, 1, 2
label_order = [-1, 0, 1]
label_map = {label: idx for idx, label in enumerate(label_order)}
df['category'] = df['category'].map(label_map)
if df['category'].isna().any():
    raise ValueError("Found unexpected category values outside [-1, 0, 1].")
df['category'] = df['category'].astype(int)
labels = df['category'].tolist()

from sklearn.model_selection import train_test_split

train_texts, test_texts , train_labels , test_labels = train_test_split(
    texts,labels,test_size = 0.2 , random_state = 42
)
#load bert tokenizer

from transformers import AutoTokenizer,AutoModelForSequenceClassification
tokenizer = AutoTokenizer.from_pretrained(
    "cardiffnlp/twitter-roberta-base-sentiment"
)

model = AutoModelForSequenceClassification.from_pretrained(
    "cardiffnlp/twitter-roberta-base-sentiment" ,
    num_labels=3
)
import torch
cuda_available = torch.cuda.is_available() and torch.cuda.device_count() > 0
device = torch.device("cuda" if cuda_available else "cpu")
print("CUDA Available:", cuda_available)
if cuda_available:
    print("GPU Name:", torch.cuda.get_device_name(0))
else:
    print("GPU Name: N/A (running on CPU)")
model.to(device)
import requests
print(requests.get("https://huggingface.co").status_code)

