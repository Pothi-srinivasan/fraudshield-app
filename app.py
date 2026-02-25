from flask import Flask, request, render_template, send_file
import pandas as pd
import joblib
import io
import matplotlib.pyplot as plt
import base64

app = Flask(__name__)

# Load model and scaler
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")

# Global variable to store latest prediction data
data = None


@app.route("/", methods=["GET", "POST"])
def home():
    global data

    if request.method == "POST":

        file = request.files.get("file")

        if file and file.filename != "":
            data = pd.read_csv(file)
            X = data.drop(["Class", "Time"], axis=1, errors="ignore")
            X["Amount"] = scaler.transform(X[["Amount"]])

            prediction = model.predict(X)
            data["Prediction"] = prediction

            fraud_count = int(sum(prediction))
            total = len(prediction)
            fraud_percent = (fraud_count / total) * 100
            normal_count = total - fraud_count

            # Create graph
            plt.figure()
            plt.bar(["Normal", "Fraud"], [normal_count, fraud_count])
            plt.title("Fraud vs Normal Transactions")

            img = io.BytesIO()
            plt.savefig(img, format="png")
            img.seek(0)

            graph_url = base64.b64encode(img.getvalue()).decode()
            plt.close()

            # Highlight fraud rows
            styled_table = data.head(20).style.apply(
                lambda row: ['background-color: #ffcccc' if row['Prediction'] == 1 else '' for _ in row],
                   axis=1
            ).to_html(index=False)

            return render_template(
                "index.html",
                tables=styled_table,
                fraud_count=fraud_count,
                total=total,
                fraud_percent=round(fraud_percent, 2),
                graph_url=graph_url
            )

        return render_template("index.html")

    return render_template("index.html")


@app.route("/download")
def download():
    global data

    if data is None:
        return "No data available to download."

    buffer = io.StringIO()
    data.to_csv(buffer, index=False)
    buffer.seek(0)

    return send_file(
        io.BytesIO(buffer.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name="prediction_results.csv"
    )


if __name__== "__main__":
    app.run(debug=True)