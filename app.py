import os
import io
import base64
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-GUI backend for rendering plots on a web server
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template_string, request, send_file
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

app = Flask(__name__)
CLEANED_FILE = "titanic_cleaned.csv"
DEFAULT_DATASET = "Titanic-Dataset.csv"

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Week 1 ML Assignment - Titanic Data Cleaning</title>
    <style>
        body { font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1100px; background: #f8fafc; color: #1e293b; padding: 0 1rem; }
        h1, h2 { color: #0f172a; }
        .card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
        .btn { background: #2563eb; color: #fff; border: none; padding: 0.6rem 1.2rem; border-radius: 6px; cursor: pointer; font-weight: 600; text-decoration: none; display: inline-block; }
        .btn:hover { background: #1d4ed8; }
        .btn-green { background: #059669; }
        .btn-green:hover { background: #047857; }
        table { width: 100%; border-collapse: collapse; font-size: 0.85rem; overflow-x: auto; display: block; }
        th, td { border: 1px solid #cbd5e1; padding: 8px; text-align: left; }
        th { background: #f1f5f9; }
        pre { background: #0f172a; color: #f8fafc; padding: 1rem; border-radius: 6px; overflow-x: auto; font-size: 0.85rem; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
        @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
    </style>
</head>
<body>
    <h1>Titanic Survival Prediction — Data Cleaning Dashboard</h1>
    <div class="card">
        <form method="POST" enctype="multipart/form-data">
            <label><strong>Upload Titanic CSV</strong> (or leave empty to auto-load <code>Titanic-Dataset.csv</code>):</label><br><br>
            <input type="file" name="file" accept=".csv">
            <button type="submit" class="btn">Run Data Cleaning Pipeline</button>
            {% if cleaned_ready %}
                <a href="/download" class="btn btn-green">Download titanic_cleaned.csv</a>
            {% endif %}
        </form>
        {% if error %}<p style="color: #dc2626; font-weight: bold;">{{ error }}</p>{% endif %}
    </div>

    {% if cleaned_ready %}
    <div class="grid">
        <div class="card">
            <h2>1. Dataset Info & Missing Values (Before)</h2>
            <pre>{{ info_str }}</pre>
            <h3>Missing Counts Before Cleaning:</h3>
            {{ missing_before | safe }}
        </div>
        <div class="card">
            <h2>2. Missing Values (After Imputation)</h2>
            {{ missing_after | safe }}
            <h3>Summary Statistics (Cleaned):</h3>
            {{ describe_html | safe }}
        </div>
    </div>

    <div class="card">
        <h2>3. Age Distribution (After Median Imputation)</h2>
        <img src="data:image/png;base64,{{ plot_url }}" alt="Age Distribution" style="max-width: 100%; height: auto;">
    </div>

    <div class="card">
        <h2>4. Cleaned & Encoded Dataset Preview (First 10 Rows)</h2>
        {{ preview_html | safe }}
    </div>
    {% endif %}
</body>
</html>
"""

def process_titanic(df):
    # Capture df.info() output
    buf = io.StringIO()
    df.info(buf=buf)
    info_str = buf.getvalue()

    missing_before = df.isnull().sum().to_frame("Missing Count").to_html()

    # Copy and clean missing values
    titanic_clean = df.copy()
    titanic_clean["Age"] = SimpleImputer(strategy="median").fit_transform(titanic_clean[["Age"]])
    titanic_clean["Fare"] = SimpleImputer(strategy="mean").fit_transform(titanic_clean[["Fare"]])
    titanic_clean["Embarked"] = SimpleImputer(strategy="most_frequent").fit_transform(titanic_clean[["Embarked"]]).ravel()

    titanic_clean["Has_Cabin"] = titanic_clean["Cabin"].notnull().astype(int)
    titanic_clean.drop(columns=["Cabin"], inplace=True)

    # Encode Sex (LabelEncoder) & Embarked (OneHotEncoder)
    titanic_clean["Sex_Encoded"] = LabelEncoder().fit_transform(titanic_clean["Sex"])
    ohe = OneHotEncoder(sparse_output=False, drop="first")
    embarked_encoded = ohe.fit_transform(titanic_clean[["Embarked"]])
    embarked_df = pd.DataFrame(
        embarked_encoded,
        columns=ohe.get_feature_names_out(["Embarked"]),
        index=titanic_clean.index
    )
    titanic_clean = pd.concat([titanic_clean, embarked_df], axis=1)
    titanic_clean.drop(columns=["Sex", "Embarked"], inplace=True)

    # Save cleaned CSV
    titanic_clean.to_csv(CLEANED_FILE, index=False)

    missing_after = titanic_clean.isnull().sum().to_frame("Missing Count").to_html()
    describe_html = titanic_clean.describe().round(2).to_html()
    preview_html = titanic_clean.head(10).to_html(index=False)

    # Generate Matplotlib/Seaborn plot into memory
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.histplot(data=titanic_clean, x="Age", bins=30, kde=True, color="#2563eb", ax=ax)
    ax.set_title("Passenger Age Distribution (After Median Imputation)")
    ax.set_xlabel("Age (Years)")
    ax.set_ylabel("Passenger Count")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    img = io.BytesIO()
    plt.savefig(img, format="png", dpi=150)
    plt.close(fig)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()

    return info_str, missing_before, missing_after, describe_html, preview_html, plot_url

@app.route("/", methods=["GET", "POST"])
def index():
    df = None
    error = None

    if request.method == "POST" and "file" in request.files and request.files["file"].filename != "":
        df = pd.read_csv(request.files["file"])
    elif os.path.exists(DEFAULT_DATASET):
        df = pd.read_csv(DEFAULT_DATASET)
    else:
        error = f"'{DEFAULT_DATASET}' not found in folder. Please upload a CSV file."

    if df is not None:
        info_str, mb, ma, desc, prev, plot = process_titanic(df)
        return render_template_string(
            HTML_TEMPLATE,
            cleaned_ready=True,
            info_str=info_str,
            missing_before=mb,
            missing_after=ma,
            describe_html=desc,
            preview_html=prev,
            plot_url=plot,
            error=error
        )

    return render_template_string(HTML_TEMPLATE, cleaned_ready=False, error=error)

@app.route("/download")
def download():
    return send_file(CLEANED_FILE, as_attachment=True)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)