import pandas as pd
import numpy as np
import re 
import nltk
import pickle
import os
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report



nltk.download('stopwords')

DATASET_PATH="dataset/IMDB Dataset.csv"
print("loading data....")

df = pd.read_csv(DATASET_PATH)
print(df.head())

print("\nTotal rows:",len(df))

stop_words=set(stopwords.words("english"))

# print(stop_words)

def clean_text(text):

    text=text.lower()
    text=re.sub(r"[^a-z\s]","",text)

    words=text.split()#this movie is great ["this","movie"]
    words=[word for word in words if word not in stop_words]

    return " ".join(words)


print("cleaning process......")

df["clean_review"] = df["review"].apply(clean_text)

print("text cleaning completed......")

print("converting  text to numbers (TF-IDF)")

vectorize = TfidfVectorizer(max_features=5000)

x = vectorize.fit_transform(df["clean_review"])
y = df["sentiment"]

print("TF-IDF vectorization completed......")

print("splitting dataset into train and test.....")
x_train,x_test,y_train,y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y

)

print("training example:",x_train.shape[0])
print("testing example:",x_test.shape[0])

print("training logistic regression model ")
model=LogisticRegression(max_iter=1000)

model.fit(x_train,y_train)

print("model training completed!!!!")

print("evaluating the model....")

y_pred=model.predict(x_test)
accurate=accuracy_score(y_test,y_pred)
print("model accuracy:",accurate)
print("classification report:")
print(classification_report(y_test,y_pred))

print("saving the model.....")

os.makedirs("model",exist_ok=True)
pickle.dump(model,open("model/sentiment_model.pkl","wb"))
pickle.dump(vectorize,open("model/vectorizer.pkl","wb"))

print("model and vectorizer completed.....!")
