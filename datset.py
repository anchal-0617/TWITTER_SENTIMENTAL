import pandas as pd
df = pd.read_csv("Twitter_Data.csv")
print(df.head())
print(df.isnull().sum())
df.dropna(inplace = True)
print("After removing null values:",df.shape)
#convert text to lowercase
df['clean_text'] = df['clean_text'].str.lower()
print(df['clean_text'].head())
print(df['category'].value_counts())
df['category'] = df['category'].astype(int)
print(df['category'].value_counts())

#Remove stopwords 

import re
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_tweet(text):
    text = text.lower()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df['clean_text'] = df['clean_text'].apply(clean_tweet)
print(df['clean_text'].head())

# convert text to Numbers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

vectorizer = TfidfVectorizer(
    max_features = 7000

)

x= vectorizer.fit_transform(df['clean_text'])
y=df['category']

x_train,x_test,y_train,y_test = train_test_split (
    x,y,test_size = 0.2 , random_state = 42
    
)

print("Training size:" , x_train.shape)
print("Testing size:",x_test.shape)

from sklearn.linear_model import LogisticRegression

log_model = LogisticRegression(max_iter=1000)
log_model.fit(x_train,y_train)

y_pred_log = log_model.predict(x_test)
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test,y_pred_log)
print("Logistic Regression Accuracy:",
      accuracy)

from sklearn.metrics import classification_report
print(classification_report(y_test,y_pred_log))

#from sklearn.naive_bayes import MultinomialNB
#from sklearn.metrics import accuracy_score , classification_report

#model = MultinomialNB()
#model.fit(x_train , y_train)
#y_pred = model.predict(x_test)
#accuracy1 = accuracy_score(y_test,y_pred_log)
#print(" Naive Bayes Accuracy:",
 #     accuracy1)

#print(classification_report(y_test,y_pred))

def predict_sentiment(text):
    text = clean_tweet(text)
    vector = vectorizer.transform([text])
    prediction = log_model.predict(vector)
    return prediction[0]

smple_tweet = "I love and hate too this man."
result = predict_sentiment(smple_tweet)

print("Predicted sentiment",result)
import torch
print("CUDA Available:",torch.cuda.is_available())
print("GPU Name:",torch.cuda.get_device_name(0))


