import re
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
#ahmed hossam

# Page settings
st.set_page_config(page_title="Arabic Fake News Detection", page_icon="📰")

# Language option for bonus feature
lang = st.sidebar.selectbox("Language", ["English", "Arabic"])

if lang == "English":
    st.title("Arabic Fake News Detection")
    st.write("This app checks if Arabic news is real or fake.")
    st.warning("This result is predicted by a machine learning model, so it may not always be correct.")
    train_text = "Train Model"
    input_text = "Write Arabic news here:"
    predict_text = "Predict"
else:
    st.title("كشف الأخبار العربية المزيفة")
    st.write("هذا التطبيق يتوقع إذا كان الخبر العربي حقيقي أو مزيف.")
    st.warning("هذا التوقع ناتج من نموذج تعلم آلة، لذلك قد لا يكون صحيحًا دائمًا.")
    train_text = "تدريب الموديل"
    input_text = "اكتب الخبر العربي هنا:"
    predict_text = "توقع"


# Function to clean Arabic text
def clean_text(text):
    text = str(text)

    # Remove links
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove English letters and numbers
    text = re.sub(r"[a-zA-Z0-9]", " ", text)

    # Remove Arabic diacritics
    text = re.sub(r"[\u064B-\u065F]", "", text)

    # Normalize Arabic letters
    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = text.replace("ؤ", "و")
    text = text.replace("ئ", "ي")

    # Keep Arabic letters only
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Load dataset
try:
    df = pd.read_csv("fake_news_data.csv")
except:
    st.error("Dataset file not found. Put fake_news_data.csv beside app.py")
    st.stop()


# Show a small part of the dataset
st.subheader("Dataset Preview")
st.dataframe(df.head())

st.write("Dataset shape:", df.shape)


# Select the needed columns
data = df[["Article_content", "Label"]].copy()

# Remove missing values
data = data.dropna()

# Clean news text
data["Article_content"] = data["Article_content"].apply(clean_text)

# Remove empty articles after cleaning
data = data[data["Article_content"] != ""]

# Prepare labels
data["Label"] = data["Label"].astype(str).str.lower().str.strip()


# Show label count before balancing
st.subheader("Original Labels Count")
st.write(data["Label"].value_counts())


# Balance the dataset because fake news rows are more than real news rows
real_news = data[data["Label"] == "real"]
fake_news = data[data["Label"] == "fake"]

min_count = min(len(real_news), len(fake_news))

real_news = real_news.sample(min_count, random_state=42)
fake_news = fake_news.sample(min_count, random_state=42)

data = pd.concat([real_news, fake_news])
data = data.sample(frac=1, random_state=42)


# Show label count after balancing
st.subheader("Balanced Labels Count")
st.write(data["Label"].value_counts())


# Choose number of rows for training
rows = st.sidebar.slider(
    "Rows used for training",
    min_value=1000,
    max_value=len(data),
    value=min(5000, len(data)),
    step=500
)

data = data.sample(rows, random_state=42)

X = data["Article_content"]
y = data["Label"]


# Train the model
if st.button(train_text):
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Convert text into numbers using TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train Logistic Regression classifier
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # Test the model
    y_pred = model.predict(X_test_vec)

    # Calculate evaluation metrics
    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    # Save model and vectorizer for prediction
    st.session_state["model"] = model
    st.session_state["vectorizer"] = vectorizer

    # Show results
    st.subheader("Model Evaluation")
    st.write("Accuracy:", round(acc, 2))
    st.write("Precision:", round(pre, 2))
    st.write("Recall:", round(rec, 2))
    st.write("F1 Score:", round(f1, 2))

    st.success("Model trained successfully")


# Input box to test new news
st.subheader("Test New Arabic News")

news = st.text_area(input_text)

if st.button(predict_text):
    if "model" not in st.session_state:
        st.warning("Train the model first")
    elif news.strip() == "":
        st.warning("Write news text first")
    else:
        # Clean and convert the new input
        cleaned_news = clean_text(news)
        news_vec = st.session_state["vectorizer"].transform([cleaned_news])

        # Predict the label
        result = st.session_state["model"].predict(news_vec)[0]

        if result == "real":
            st.success("Prediction: Real News")
        else:
            st.error("Prediction: Fake News")

            #streamlit run app.py
            #git add .
            #git commit -m "update code"
            #git push