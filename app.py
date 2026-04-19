import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans

# ===============================
# Load Dataset
# ===============================
try:
    data = pd.read_csv("winequality-red.csv")
except:
    st.error("❌ Dataset file not found! Put 'winequality-red.csv' in same folder.")
    st.stop()

# Convert to binary classification
data['quality'] = data['quality'].apply(lambda x: 1 if x >= 7 else 0)

X = data.drop('quality', axis=1)
y = data['quality']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# UI
# ===============================
st.title("🍷 Wine Quality Prediction Dashboard")
st.markdown("### Machine Learning Model Comparison App")

# Sidebar
st.sidebar.header("⚙️ Settings")

model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["Logistic Regression", "Decision Tree", "SVM", "Naive Bayes", "K-Means"]
)

st.sidebar.subheader("📊 Dataset Info")
st.sidebar.write("Rows:", data.shape[0])
st.sidebar.write("Columns:", data.shape[1])

# ===============================
# Train Model
# ===============================
if st.button("🚀 Train Model"):

    if model_choice == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        st.success(f"Accuracy: {acc:.2f}")

    elif model_choice == "Decision Tree":
        model = DecisionTreeClassifier()
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        st.success(f"Accuracy: {acc:.2f}")

    elif model_choice == "SVM":
        model = SVC()
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        st.success(f"Accuracy: {acc:.2f}")

    elif model_choice == "Naive Bayes":
        model = GaussianNB()
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        st.success(f"Accuracy: {acc:.2f}")

    elif model_choice == "K-Means":
        kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
        kmeans.fit(X)
        st.success("Clustering Completed!")
        st.write("Inertia:", kmeans.inertia_)

# ===============================
# Show Dataset
# ===============================
if st.button("📊 Show Dataset"):
    st.dataframe(data.head())

# ===============================
# Visualizations
# ===============================
if st.button("📉 Show Graphs"):

    st.subheader("Feature Distribution")

    fig1, ax1 = plt.subplots(figsize=(10, 8))
    data.hist(ax=ax1)
    st.pyplot(fig1)

    st.subheader("Correlation Heatmap")

    fig2, ax2 = plt.subplots(figsize=(8, 6))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm", ax=ax2)
    st.pyplot(fig2)

# ===============================
# Compare Models
# ===============================
if st.button("📈 Compare All Models"):

    results = {}

    # Classification Models
    lr = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    results["Logistic"] = lr.score(X_test, y_test)

    dt = DecisionTreeClassifier().fit(X_train, y_train)
    results["Decision Tree"] = dt.score(X_test, y_test)

    svm = SVC().fit(X_train, y_train)
    results["SVM"] = svm.score(X_test, y_test)

    nb = GaussianNB().fit(X_train, y_train)
    results["Naive Bayes"] = nb.score(X_test, y_test)

    st.subheader("📊 Classification Model Accuracy")
    st.write(results)

    # Graph for classification models
    fig3, ax3 = plt.subplots()
    ax3.bar(results.keys(), results.values())
    ax3.set_ylabel("Accuracy")
    ax3.set_title("Model Comparison")
    plt.xticks(rotation=30)
    st.pyplot(fig3)

    # ===============================
    # K-Means (Separate Section)
    # ===============================
    st.subheader("🔵 K-Means Clustering")

    kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
    kmeans.fit(X)

    st.write("Inertia (Lower is better):", kmeans.inertia_)

    # K-Means Visualization
    fig4, ax4 = plt.subplots()
    ax4.scatter(X.iloc[:, 0], X.iloc[:, 1], c=kmeans.labels_)
    ax4.set_xlabel("Feature 1")
    ax4.set_ylabel("Feature 2")
    ax4.set_title("K-Means Clustering")
    st.pyplot(fig4)