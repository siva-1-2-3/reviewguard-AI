from flask import Flask, render_template, request, jsonify, redirect, session
import pickle, os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)
app.secret_key = "secret123"

model = None
vectorizer = None

# ---------- MODEL ----------
def train_model():
    global model, vectorizer

    reviews = [
        "Amazing product", "Worst product",
        "Excellent quality", "Fake item waste",
        "Very useful", "Bad experience",
        "Highly recommended", "Not worth"
    ]
    labels = [1,0,1,0,1,0,1,0]

    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(reviews)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, labels)

    pickle.dump(model, open('model.pkl','wb'))
    pickle.dump(vectorizer, open('vectorizer.pkl','wb'))

def load_model():
    global model, vectorizer
    if os.path.exists('model.pkl'):
        model = pickle.load(open('model.pkl','rb'))
        vectorizer = pickle.load(open('vectorizer.pkl','rb'))
    else:
        train_model()

# ---------- ROUTES ----------
@app.route('/')
def home():
    if 'user' in session:
        return redirect('/dashboard')
    return redirect('/login')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        user = request.form['username']
        pwd = request.form['password']

        if user == "user1" and pwd == "user123":
            session['user'] = user
            return redirect('/dashboard')
        else:
            return render_template("login.html", error="Invalid Login")

    return render_template("login.html")

@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect('/login')
    return render_template("dashboard.html")

@app.route('/analyzer')
def analyzer():
    if 'user' not in session:
        return redirect('/login')
    return render_template("analyzer.html")

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')

# ---------- LOGIC ----------
def predict_rating(text):
    text = text.lower()
    if "excellent" in text or "amazing" in text:
        return 5
    elif "good" in text:
        return 4
    elif "average" in text:
        return 3
    elif "bad" in text:
        return 2
    else:
        return 1

@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session:
        return jsonify({"error":"Unauthorized"})

    load_model()
    review = request.json.get("review","")

    vec = vectorizer.transform([review])
    pred = model.predict(vec)[0]

    return jsonify({
        "result": "Real" if pred==1 else "Fake",
        "rating": predict_rating(review)
    })

@app.route('/analyze_url', methods=['POST'])
def analyze_url():
    if 'user' not in session:
        return jsonify({"error":"Unauthorized"})

    load_model()

    reviews = [
        "Amazing product highly recommend",
        "Worst product waste money",
        "Very good quality",
        "Fake item not worth",
        "Excellent product loved it"
    ]

    results=[]
    real,fake=0,0
    total_rating=0

    for r in reviews:
        vec = vectorizer.transform([r])
        pred = model.predict(vec)[0]

        label = "Real" if pred==1 else "Fake"
        rating = predict_rating(r)

        total_rating += rating

        results.append({
            "text": r,
            "label": label,
            "rating": rating
        })

        if pred==1: real+=1
        else: fake+=1

    avg = total_rating/len(reviews)
    status = "Genuine" if real>fake else "Suspicious"

    return jsonify({
        "reviews": results,
        "real": real,
        "fake": fake,
        "avg_rating": round(avg,1),
        "status": status
    })

if __name__ == "__main__":
    app.run(debug=True)