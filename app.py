from flask import Flask, request, render_template
import joblib

from train_model import clean_text

app = Flask(__name__)

model = joblib.load("model/sentiment_model.pkl")
vectorize = joblib.load("model/vectorizer.pkl")

@app.route('/',methods=['GET','POST'])
def home():
  
    review=""
    sentiment=""
    if request.method=='POST':
        review=request.form['review']
        review=clean_text(review)
        review=vectorize.transform([review])
        prediction=model.predict(review)
        sentiment=prediction[0]
    return render_template('index.html',
                                sentiment=sentiment,
                                review=review
                            )

if __name__ == '__main__':
    app.run(debug=True)