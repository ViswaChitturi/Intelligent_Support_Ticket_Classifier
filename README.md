<h1 align="center">🤖 Intelligent Support Ticket Classifier API</h1>

<p align="center">
  <b>Automate. Analyze. Prioritize.</b><br/>
  A Machine Learning-powered NLP API that classifies, prioritizes, and extracts insights from customer support tickets — in real-time.
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-%E2%9A%A1%20Lightning%20Fast-brightgreen?logo=fastapi&logoColor=white" /></a>
  <a href="https://www.docker.com/"><img src="https://img.shields.io/badge/Docker-Ready-blue?logo=docker&logoColor=white" /></a>
  <a href="#"><img src="https://img.shields.io/badge/License-MIT-green.svg" /></a>
</p>

---

# 🤖 Intelligent Support Ticket Classifier API

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-%E2%9A%A1%20Lightning%20Fast-brightgreen?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue?logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> 🧠 An end-to-end **Machine Learning-powered NLP API** for real-time customer support ticket classification, emotion analysis, and entity extraction.

---

## 🌟 Overview

Modern support systems handle thousands of tickets every day.  
This project automates the process of **categorizing**, **prioritizing**, and **extracting key information** from incoming text — enabling **instant routing and response automation**.

---

## ✨ Features

### 🧩 1. Multi-Label Category Classification
- Built using `scikit-learn` (`OneVsRestClassifier` + `LogisticRegression`)
- Supports multiple categories per ticket  
- **Categories:** 🛍️ Shipping & E-commerce | 🧩 Technical Support | 💳 Billing & Payments | 👤 Account Support | 💬 General Inquiry

### ❤️ 2. Emotion & Priority Detection
- Powered by **DistilBERT** (Hugging Face `transformers`)
- Detects customer **emotions** like `anger`, `joy`, `sadness`, `fear`, etc.
- Combines emotion + category for **priority ranking:** `Low`, `Medium`, `High`, `Critical`

### 🔍 3. Named Entity Recognition (NER)
- Combines `spaCy` + **custom regex rules**
- Extracts key entities: `ORDER_ID`, `EMAIL`, `DATE`, `MONEY`, `GPE`

---

## 🧠 Architecture

```bash
📨 Incoming Ticket
       ↓
🧩 NLP Pipeline
   ├── Category Classifier (Scikit-learn)
   ├── Emotion Analyzer (DistilBERT)
   └── NER Engine (spaCy + Regex)
       ↓
🧠 Logic Engine → Priority Decision
       ↓
📊 JSON Response (Structured Output)
```

---

## 🚀 Quick Start

### 🐳 Run with Docker (Recommended)

**Prerequisite:** Docker Desktop running

```bash
# Build image
docker build -t ticket_analyzer .

# Run container
docker run -d -p 8000:8000 --name my-ticket-api ticket_analyzer
```

Your API is live at **http://127.0.0.1:8000** 🎉

---

### 💻 Run Locally (Development)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # (Windows: .\venv\Scripts\activate)

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Train model
python train_category_model.py

# Run server
uvicorn app.main:app --reload
```

---

## 🧪 Example Tests

### Test 1: Shipping Complaint (Sadness)

```bash
curl -X POST "http://127.0.0.1:8000/analyze-ticket" -H "Content-Type: application/json" -d '{"text": "I am so sad, my order #A-552-B arrived broken. I need a replacement."}'
```

**Response:**
```json
{
  "categories": ["Shipping & E-commerce"],
  "priority": "Medium",
  "emotion": "sadness",
  "entities": { "ORDER_ID": "A-552-B" }
}
```

---

### Test 2: Account Hacked (Fear)

```bash
curl -X POST "http://127.0.0.1:8000/analyze-ticket" -H "Content-Type: application/json" -d '{"text": "HELP! My account was hacked and I can’t log in. I’m really scared someone has my data."}'
```

**Response:**
```json
{
  "categories": ["Account Support"],
  "priority": "Critical",
  "emotion": "fear",
  "entities": {}
}
```

---

### Test 3: Billing + Legal (Anger)

```bash
curl -X POST "http://127.0.0.1:8000/analyze-ticket" -H "Content-Type: application/json" -d '{"text": "This is a legal warning. I found a fraudulent $250 charge on my account. This is theft!"}'
```

**Response:**
```json
{
  "categories": ["Billing & Payments"],
  "priority": "Critical",
  "emotion": "anger",
  "entities": { "MONEY": "$250" }
}
```

---

## 🧰 Tech Stack

| Layer | Tools Used |
|-------|-------------|
| **ML/NLP** | scikit-learn, spaCy, transformers (DistilBERT) |
| **API Framework** | FastAPI |
| **Containerization** | Docker |
| **Data Handling** | pandas, regex, csv |
| **Testing & Docs** | FastAPI Docs, curl |

---

## 📈 Future Improvements

- Fine-tune BERT for multi-label classification  
- Integrate with real-time email/chatbot pipelines  
- Store ticket logs in a database  
- Add analytics dashboard for visualization  

---

## 👨‍💻 Author

**Viswateja Chitturi**  
💼 Machine Learning & AI Developer  
🔗 [GitHub](#) • [LinkedIn](#)

---

## ⭐ Support

If you like this project, **star ⭐ the repo** to show support!  
Your feedback helps improve future versions 🚀
