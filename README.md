# CodeAlpha_ChatbotForFAQs

> **CodeAlpha Artificial Intelligence Internship — Task 2: Chatbot for FAQs**  
> An intelligent FAQ chatbot built with **Python**, **NLTK**, **Scikit-learn**, and **Streamlit** using NLP text preprocessing, TF-IDF vectorization, and Cosine Similarity matching.

---

## 📌 Project Overview

This project implements an interactive conversational FAQ assistant for an e-commerce platform (**ShopEase**). It allows users to ask free-form questions about orders, payments, shipments, refunds, and warranties.

Instead of rigid keyword matching, the chatbot understands natural language variations, typos, and synonyms through an NLP preprocessing pipeline and vector space similarity calculation. When questions are ambiguous or off-topic, it gracefully triggers a fallback response with recommended related questions.

---

## 🧠 NLP Workflow & Architecture

```
User Query / FAQ Text
         │
         ▼
┌──────────────────────────────────────────────┐
│        NLTK NLP Preprocessing Pipeline       │
├──────────────────────────────────────────────┤
│ 1. Lowercasing & Special Character Removal   │
│ 2. Tokenization (word_tokenize)              │
│ 3. Stopword Removal (Customized Stopwords)   │
│ 4. Lemmatization (WordNetLemmatizer)         │
└──────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────┐
│          Scikit-Learn Vectorization          │
├──────────────────────────────────────────────┤
│ • Word-level TF-IDF (Unigrams & Bigrams)     │
│ • Character n-gram TF-IDF (Typo Resilience)  │
└──────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────┐
│        Cosine Similarity Computation         │
├──────────────────────────────────────────────┤
│ Compare User Vector against Knowledge Base   │
│ Sim(Q, D) = (Q · D) / (||Q|| × ||D||)        │
└──────────────────────────────────────────────┘
         │
         ├── Similarity >= Threshold (e.g., 0.25) ──► Return Matched FAQ Answer
         │
         └── Similarity < Threshold ───────────────► Trigger Fallback + Suggestions
```

---

## ✨ Features

- **Structured Knowledge Base (`faqs.json`)**: Curated with 32 realistic question-answer pairs with associated semantic tags.
- **Robust NLP Preprocessing**:
  - Automatically verifies and downloads necessary NLTK datasets (`punkt`, `punkt_tab`, `stopwords`, `wordnet`).
  - Preserves critical question intent words (e.g., *how*, *when*, *why*).
  - Handles plural forms, irregular verbs, and tense forms via lemmatization.
- **Blended Similarity Engine**:
  - Combines **word-level TF-IDF** (captures semantic intent) with **sublinear char n-grams** (handles misspellings and partial matches).
  - Uses `cosine_similarity` to rank knowledge base entries.
- **Confidence Threshold**:
  - User-adjustable threshold (default `0.25`) to prevent hallucinations or irrelevant answers on out-of-domain queries.
- **Interactive Streamlit UI**:
  - Modern chat design with `st.chat_message` and `st.chat_input`.
  - Persistent conversation state using `st.session_state`.
  - Clickable sample FAQ buttons in the sidebar for instant one-click testing.
  - "Clear Chat History" button.
  - Optional debug metadata display showing exact cosine similarity scores and matched questions.

---

## 📁 Repository Structure

```
CodeAlpha_ChatbotForFAQs/
│
├── app.py              # Main application (NLP pipeline, TF-IDF engine, Streamlit UI)
├── faq_engine.py       # Modular backend engine and preprocessing utilities
├── faqs.json           # Curated FAQ dataset (32 Q&A pairs with metadata)
├── requirements.txt    # Project dependencies
└── README.md           # Documentation and setup instructions
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Danish8558/CodeAlpha_ChatbotForFAQs.git
cd CodeAlpha_ChatbotForFAQs
```

### 2. Set Up a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 Running the Application

Launch the Streamlit web application:
```bash
streamlit run app.py
```

The app will start and automatically open in your default browser at:
```
Local URL: http://localhost:8501
```

---

## 🧪 Example Test Queries

| User Query | Matched FAQ | Similarity Score | Result |
| :--- | :--- | :---: | :--- |
| *"How can I track my package?"* | *How can I track my order?* | `~0.58` | Correct Answer |
| *"Can I return an item if it doesn't fit?"* | *What is your return policy?* | `~0.49` | Correct Answer |
| *"hw to cancel my ordr"* (typo test) | *How do I cancel my order?* | `~0.42` | Correct Answer |
| *"What is the weather in New York?"* | None (Out of Domain) | `< 0.10` | Fallback Response |

---

## 🛠️ Customizing the FAQ Dataset

To adapt this chatbot to another domain (e.g., University Admissions, Healthcare, or Technical Support), simply edit or replace `faqs.json`:

```json
{
  "topic": "Your Domain Name",
  "faqs": [
    {
      "question": "What are your business hours?",
      "answer": "We are open Monday through Friday from 9 AM to 6 PM EST.",
      "tags": "hours opening timing contact schedule"
    }
  ]
}
```

---

## 📜 License & Acknowledgments

Developed as part of the **CodeAlpha Artificial Intelligence Internship** for **Task 2: Chatbot for FAQs**.
Distributed under the MIT License.
