import pickle
from flask import Flask, render_template, request

app = Flask(__name__)
model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

@app.route("/")
def Home():
    return render_template('index.html')

@app.route("/submit", methods=['POST'])
def submit():
    input_data = [request.form['title'] + ' ' + request.form['location'] + ' ' + request.form['department'] + ' ' +
                  request.form['profile'] + ' ' + request.form['req'] + ' ' + request.form['ben'] + ' ' +
                  request.form['emptype'] + ' ' + request.form['exp'] + ' ' + request.form['edu'] + ' ' +
                  request.form['indu'] + ' ' + request.form['func'] + ' ' + request.form['des']]

    input_data_features = vectorizer.transform(input_data)
    prediction = model.predict(input_data_features)

    if prediction[0] == 1:
        result = "⚠️ This job post seems to be FRAUDULENT. Please verify before applying!"
        status = "Fake"
    else:
        result = "✅ This job post appears to be REAL. It seems safe to proceed."
        status = "Real"

    return render_template('result.html', result=result, status=status)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
