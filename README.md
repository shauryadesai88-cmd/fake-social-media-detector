# 🕵️ Fake Profile Detection using ANN

A machine learning web application that predicts whether a social media profile is **fake or real** based on user activity and profile features.

---

## 📌 Overview

This project uses an **Artificial Neural Network (ANN)** model to analyze profile data such as followers, activity, and account settings. The model outputs a probability score indicating the likelihood of the profile being fake.

The application is built with an interactive UI using Streamlit, making it easy to test different profile scenarios.

---

## 🚀 Features

* Interactive web interface
* Real-time fake/real prediction
* Probability-based output
* User-friendly dashboard with tabs
* Visual feedback and risk interpretation

---

## 🛠️ Technologies Used

* Python
* **Streamlit** – UI and deployment
* **Keras** – ANN model
* Pandas & NumPy – Data handling

---

## ⚙️ Input Features

The model uses the following features:

* Followers count
* Following (friends) count
* Number of posts (statuses)
* Favourites/likes count
* Listed count
* Geo-tagging enabled (Yes/No)
* Background image usage (Yes/No)
* Profile language

---

## ▶️ How to Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/fake-profile-detector.git
cd fake-profile-detector
```

---

### 2. Install dependencies

```bash
pip install streamlit pandas numpy tensorflow keras
```

---

### 3. Add the model file

Place your trained model file in the project directory:

```
fake_real_profile_model.h5
```

---

### 4. Run the app

```bash
streamlit run app.py
```

---

### 5. Open in browser

Streamlit will automatically open:

```
http://localhost:8501
```

---

## 📊 Output

* Prediction: **Fake or Real Profile**
* Probability score (%)
* Risk interpretation


