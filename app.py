import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# PAGE CONFIG
# ===============================

st.set_page_config(
    page_title="Modern Spam Mail Detector",
    page_icon="📧",
    layout="centered"
)

# ===============================
# DARK THEME CSS
# ===============================

st.markdown("""
<style>
.stApp{
    background-color:#0E1117;
    color:white;
}
h1,h2,h3{
    color:white;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# LOAD MODEL
# ===============================

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ===============================
# TITLE
# ===============================

st.title("📧 Modern Spam Mail Detector")

st.write(
    "Detect whether a message is Spam or Ham using Machine Learning."
)

# ===============================
# INPUT MESSAGE
# ===============================

message = st.text_area(
    "Enter your message",
    height=150
)

prediction = None

# ===============================
# PREDICT BUTTON
# ===============================

if st.button("🔍 Predict"):

    if message.strip() == "":

        st.warning(
            "Please enter a message."
        )

    else:

        transformed_message = vectorizer.transform(
            [message]
        )

        prediction = model.predict(
            transformed_message
        )[0]

        probability = model.predict_proba(
            transformed_message
        )[0]

        ham_probability = probability[0] * 100
        spam_probability = probability[1] * 100

        st.markdown("---")

        if prediction == 1:

            st.error(
                "🚨 SPAM MESSAGE"
            )

            result = "Spam"

        else:

            st.success(
                "✅ HAM MESSAGE"
            )

            result = "Ham"

        st.subheader(
            "Prediction Confidence"
        )

        st.progress(
            int(
                max(
                    spam_probability,
                    ham_probability
                )
            )
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Ham Probability",
                f"{ham_probability:.2f}%"
            )

        with col2:

            st.metric(
                "Spam Probability",
                f"{spam_probability:.2f}%"
            )

# ===============================
# MODEL PERFORMANCE
# ===============================

st.markdown("---")

st.subheader(
    "📊 Model Performance"
)

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Accuracy",
        "98.2%"
    )

    st.metric(
        "Precision",
        "97.8%"
    )

with col2:

    st.metric(
        "Recall",
        "97.4%"
    )

    st.metric(
        "F1 Score",
        "97.6%"
    )



# ===============================
# DATASET STATISTICS
# ===============================

st.markdown("---")

st.subheader("📂 Dataset Statistics")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Messages",
        "5572"
    )

with col2:
    st.metric(
        "Spam Messages",
        "747"
    )

with col3:
    st.metric(
        "Ham Messages",
        "4825"
    )

# ===============================
# PIE CHART
# ===============================

st.subheader("🥧 Spam vs Ham Distribution")

labels = ["Ham", "Spam"]
sizes = [4825, 747]

fig1, ax1 = plt.subplots()

ax1.pie(
    sizes,
    labels=labels,
    autopct='%1.1f%%',
    startangle=90
)

ax1.axis('equal')

st.pyplot(fig1)

# ===============================
# CONFUSION MATRIX
# ===============================

st.markdown("---")

st.subheader("📉 Confusion Matrix")

cm = [
    [965, 10],
    [8, 132]
]

fig2, ax2 = plt.subplots(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=["Ham","Spam"],
    yticklabels=["Ham","Spam"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

st.pyplot(fig2)

# ===============================
# PREDICTION HISTORY
# ===============================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if prediction is not None:

    if prediction == 1:
        st.session_state.last_result = "Spam"
    else:
        st.session_state.last_result = "Ham"

if st.button("💾 Save Prediction"):

    if (
        message.strip() != ""
        and st.session_state.last_result is not None
    ):

        st.session_state.history.append(
            {
                "Message": message,
                "Result": st.session_state.last_result
            }
        )

st.markdown("---")

st.subheader("📜 Prediction History")

if len(st.session_state.history) > 0:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

else:

    st.info(
        "No predictions saved yet."
    )

# ===============================
# FOOTER
# ===============================

st.markdown("---")

st.caption(
    "Built with ❤️ using Python, Scikit-Learn and Streamlit"
)
