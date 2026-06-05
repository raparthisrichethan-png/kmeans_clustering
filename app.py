import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

st.title("K-Means Clustering App")

# Load trained model
model = joblib.load("model/kmeans_model.pkl")

file = st.file_uploader("Upload CSV File", type="csv")

if file:

    df = pd.read_csv(file)

    st.write("### Dataset Preview")
    st.dataframe(df.head())

    # Remove unwanted columns
    drop_cols = [
        "Column1", "Column2", "Column3",
        "Column4", "status_id", "status_published"
    ]

    df = df.drop(columns=drop_cols, errors="ignore")

    # Encode categorical column
    if "status_type" in df.columns:
        df["status_type"] = LabelEncoder().fit_transform(df["status_type"])

    # Scale features
    scaled_df = MinMaxScaler().fit_transform(df)

    # Predict clusters
    df["Cluster"] = model.predict(scaled_df)

    st.write("### Cluster Results")
    st.dataframe(df)

    st.write("### Cluster Distribution")
    st.bar_chart(df["Cluster"].value_counts())

    st.download_button(
        "Download Results",
        df.to_csv(index=False),
        "clustered_output.csv",
        "text/csv"
    )

else:
    st.write("Upload a CSV file to start clustering.")