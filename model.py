"""
Kumparan's Model Interface

This is an interface file to implement your model.

You must implement `train` method and `predict` method.

`train` is a method to train your model. You can read
training data, preprocess and perform the training inside
this method.

`predict` is a method to run the prediction using your
trained model. This method depends on the task that you
are solving, please read the instruction that sent by
the Kumparan team for what is the input and the output
of the method.

In this interface, we implement `save` method to helps you
save your trained model. You may not edit this directly.

You can add more initialization parameter and define
new methods to the Model class.

Usage:
Install `kumparanian` first:

    pip install kumparanian

Run

    python model.py

It will run the training and save your trained model to
file `model.pickle`.
"""

"""
Kumparan's Model Interface

This is an interface file to implement your model.
"""

from kumparanian import ds

# Import libraries
import pandas as pd
import numpy as np
import re, string
import nltk
from nltk.tokenize import word_tokenize
# from nltk.stem import WordNetLemmatizer
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

from sklearn import preprocessing
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


class Model:

    def __init__(self):
 
        self.mapping = {
            "Ekonomi": "Ekonomi",
            "Bisnis": "Ekonomi",
            "Keuangan": "Ekonomi",

            "Sepak Bola": "Olahraga",
            "Sports": "Olahraga",
            "MotoGP": "Olahraga",

            "Hiburan": "Hiburan",
            "K-Pop": "Hiburan",
            "Horor": "Hiburan",
            "Otomotif": "Hiburan",

            "Lifestyle": "Sosial & Gaya Hidup",
            "Personal": "Sosial & Gaya Hidup",
            "Travel": "Sosial & Gaya Hidup",
            "Kesehatan": "Sosial & Gaya Hidup",
            "Health": "Sosial & Gaya Hidup",
            "Obat-obatan": "Sosial & Gaya Hidup",
            "Sejarah": "Sosial & Gaya Hidup",
            "Pendidikan": "Sosial & Gaya Hidup",
            "Politik": "Sosial & Gaya Hidup",
            "Pilgub Jatim": "Sosial & Gaya Hidup",

            "Haji": "Haji",

            "Internasional": "Berita Umum",
            "Teknologi": "Berita Umum",
            "Sains": "Berita Umum",
            "Regional": "Berita Umum",
            "Jakarta": "Berita Umum",
            "Bojonegoro": "Berita Umum",
            "Hukum": "Berita Umum",
            "KPK": "Berita Umum",
        }

        # nltk.download('punkt')
        # nltk.download('wordnet')
        # nltk.download('omw-1.4')

        factory = StopWordRemoverFactory()
        
        self.stopwords = factory.get_stop_words()
        self.stemmer = StemmerFactory().create_stemmer()
        # self.lemmatizer = WordNetLemmatizer()

        self.label_encoder = preprocessing.LabelEncoder()

        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer()),
            ('chi2', SelectKBest(chi2)),
            ('svc', LinearSVC())
        ])

        self.param_grid = {
            'tfidf__max_features': [20000, 50000],
            'tfidf__min_df': [2, 3],
            'tfidf__max_df': [0.9, 0.95],
            'chi2__k': [3000, 5000],
            'svc__C': [0.5, 1],
        }

        self.model = None  
        self.df = None     


    def clean_text(self, text):
        text = text.lower()
        text = ' '.join(re.sub("(@[A-Za-z0-9]+)|([^0-9A-Za-z \t])|(\w+:\/\/\S+)", " ", text).split())
        text = re.sub(r'\@\w+|\#\w+|\d+', '', text)

        punct = str.maketrans('', '', string.punctuation + string.digits)
        text = text.translate(punct)

        tokens = word_tokenize(text)
        tokens = [w for w in tokens if w not in self.stopwords]

        stemmed = [self.stemmer.stem(w) for w in tokens]
        return " ".join(stemmed)

    def train(self):
    
        df = pd.read_csv("clean_data.csv")
  
        df = df.dropna(subset=['article_content'])

        df['article_topic_new'] = df['article_topic'].map(self.mapping)

        df['clean_teks'] = df['article_content'].apply(self.clean_text)

        df['Category_target'] = self.label_encoder.fit_transform(df['article_topic_new'])

        self.df = df

        X = df['clean_teks']
        y = df['Category_target']

        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        test_df  = pd.DataFrame({'clean_teks': X_test, 'Category_target': y_test})
        test_df.to_csv("test_data.csv", index=False)
        print("test data saved as CSV.")

        grid = GridSearchCV(
            estimator=self.pipeline,
            param_grid=self.param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )

        grid.fit(X_train, y_train)

        print("Best Parameters:", grid.best_params_)
        print("Best CV Accuracy:", grid.best_score_)

        self.model = grid.best_estimator_

        y_train_pred = self.model.predict(X_train)
        y_test_pred  = self.model.predict(X_test)

        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        print(f"Training Accuracy : {train_acc:.4f}")
        print(f"Testing Accuracy  : {test_acc:.4f}")


    def predict(self, input):
 
        if self.model is None:
            raise ValueError("Model belum dilatih, jalankan train() dulu.")

        raw_text = input["clean_teks"]
        clean = self.clean_text(raw_text)

        pred_label = self.model.predict([clean])[0]
        final_label = self.label_encoder.inverse_transform([pred_label])[0]

        return final_label

    def save(self):
        ds.model.save(
            model_object=self.model, 
            label_encoder_object=self.label_encoder,
            preprocessor_object=self.model,
            model_path="best_model.pkl",
            file_path="label_encoder.pkl"
        )


if __name__ == '__main__':
    model = Model()
    model.train()
    model.save()
    print("Model saved to model.pickle")

