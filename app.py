from flask import Flask, render_template, request
import yfinance as yf
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    graph = None

    if request.method == "POST":
        stock = request.form["stock"]

        data = yf.download(stock, period="1y")

        # Prediction
        data["Prediction"] = data["Close"].shift(-1)
        X = np.array(data[["Close"]])[:-1]
        y = np.array(data["Prediction"])[:-1]

        model = LinearRegression()
        model.fit(X, y)

        last_price = np.array(data[["Close"]].tail(1))
        prediction = model.predict(last_price)[0]

        # Create graph
        plt.figure()
        plt.plot(data["Close"])
        plt.title(f"{stock} Closing Price")
        plt.xlabel("Days")
        plt.ylabel("Price")

        if not os.path.exists("static"):
            os.makedirs("static")

        graph = "static/graph.png"
        plt.savefig(graph)
        plt.close()

    return render_template("index.html", prediction=prediction, graph=graph)

if __name__ == "__main__":
    app.run(debug=True)