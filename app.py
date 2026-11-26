"""
=============================================================================
CodeAlpha Artificial Intelligence Internship
Task 2: Chatbot for FAQs
-----------------------------------------------------------------------------
A modular FAQ Chatbot application built with Python, NLTK, Scikit-learn,
and Streamlit. Preprocesses natural language queries and matches them
against an FAQ dataset using TF-IDF vectorization and Cosine Similarity.
=============================================================================
"""

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. NLTK Resource Management & Setup
# ---------------------------------------------------------------------------
def init_nltk_resources() -> None:
    """
    Ensure all required NLTK datasets and models are downloaded.
    Checks for punkt, punkt_tab, stopwords, and wordnet.
    """
    required_packages = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, package_name in required_packages:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception as e:
                # Fallback gracefully if offline or download fails
                pass


init_nltk_resources()


# ---------------------------------------------------------------------------
# 2. NLP Preprocessing Pipeline
# ---------------------------------------------------------------------------
class TextPreprocessor:
    """
    Handles end-to-end NLP preprocessing:
    - Lowercasing
    - Punctuation removal
    - Tokenization
    - Stopword filtering
    - Lemmatization (WordNet)
    """

    def __init__(self):
        try:
            self.stop_words = set(stopwords.words("english"))
        except Exception:
            # Fallback stopwords in case NLTK data is unavailable
            self.stop_words = {
                "a", "an", "the", "is", "are", "was", "were", "be", "been", "am",
                "i", "me", "my", "we", "our", "you", "your", "it", "its", "to",
                "of", "in", "on", "for", "with", "at", "by", "from", "and", "or",
                "do", "does", "did", "can", "could", "would", "should", "will",
            }

        # Conversational filler words common in user questions
        conversational_fillers = {
            "want", "know", "tell", "need", "help", "please", "like", "info",
            "information", "about", "give", "get", "details", "say", "see", "look",
            "check", "find", "ask", "wondering", "item", "product",
        }
        self.stop_words.update(conversational_fillers)

        try:
            self.lemmatizer = WordNetLemmatizer()
            # Test lemmatizer functionality
            self.lemmatizer.lemmatize("orders")
            self.has_lemmatizer = True
        except Exception:
            self.has_lemmatizer = False

    def lemmatize_token(self, token: str) -> str:
        """Lemmatizes token as noun and verb if available."""
        if not self.has_lemmatizer:
            # Simple suffix stripper fallback
            return token[:-1] if token.endswith("s") and len(token) > 3 else token
        try:
            lemma = self.lemmatizer.lemmatize(token, pos="n")
            lemma = self.lemmatizer.lemmatize(lemma, pos="v")
            return lemma
        except Exception:
            return token

    def preprocess(self, text: str) -> str:
        """
        Executes full preprocessing:
        1. Lowercase
        2. Remove punctuation and special characters
        3. Tokenize
        4. Remove stopwords
        5. Lemmatize tokens
        """
        if not text or not isinstance(text, str):
            return ""

        # 1 & 2: Lowercase and strip punctuation
        cleaned_text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())

        # 3. Tokenize
        try:
            tokens = nltk.word_tokenize(cleaned_text)
        except Exception:
            tokens = re.findall(r"\b[a-zA-Z0-9]+\b", cleaned_text)

        # 4 & 5: Filter stopwords, remove non-alphanumeric, and lemmatize
        processed_tokens = [
            self.lemmatize_token(token)
            for token in tokens
            if token.isalnum() and token not in self.stop_words
        ]

        return " ".join(processed_tokens)


# ---------------------------------------------------------------------------
# 3. FAQ Matching Engine (TF-IDF & Cosine Similarity)
# ---------------------------------------------------------------------------
class FAQChatbotEngine:
    """
    Core AI engine that vectorizes FAQ knowledge base and incoming queries
    using TF-IDF, then computes Cosine Similarity to find the best match.
    """

    def __init__(self, dataset_path: Path, confidence_threshold: float = 0.20):
        self.dataset_path = dataset_path
        self.threshold = confidence_threshold
        self.preprocessor = TextPreprocessor()

        # Load Knowledge Base
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.topic: str = data.get("topic", "Frequently Asked Questions")
        self.faqs: List[Dict[str, str]] = data.get("faqs", [])

        # Build corpus by blending preprocessed question (weighted 2x) and keywords/tags
        self.corpus: List[str] = []
        for faq in self.faqs:
            q_text = faq.get("question", "")
            tags_text = faq.get("tags", "")
            combined = f"{q_text} {q_text} {tags_text}"
            self.corpus.append(self.preprocessor.preprocess(combined))

        # Vectorization: word-level (1-2 ngrams) + char n-grams for typo-tolerance
        self.word_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

        self.word_matrix = self.word_vectorizer.fit_transform(self.corpus)
        self.char_matrix = self.char_vectorizer.fit_transform(self.corpus)

    def find_match(self, user_query: str, top_k: int = 3) -> Tuple[Optional[Dict[str, str]], float, List[str]]:
        """
        Calculates cosine similarity between user query and stored FAQ vectors.
        Returns (best_match_faq, highest_similarity_score, alternative_questions).
        """
        clean_query = self.preprocessor.preprocess(user_query)
        if not clean_query.strip():
            # Fallback to alphanumeric tokens if all words were stopwords
            raw_tokens = re.findall(r"\b[a-zA-Z0-9]+\b", user_query.lower())
            clean_query = " ".join([self.preprocessor.lemmatize_token(t) for t in raw_tokens])
            if not clean_query.strip():
                return None, 0.0, []

        query_word_vec = self.word_vectorizer.transform([clean_query])
        query_char_vec = self.char_vectorizer.transform([clean_query])

        # Blended cosine similarity (70% word semantics + 30% char matching)
        word_sims = cosine_similarity(query_word_vec, self.word_matrix)[0]
        char_sims = cosine_similarity(query_char_vec, self.char_matrix)[0]
        blended_sims = (0.70 * word_sims) + (0.30 * char_sims)

        ranked_indices = blended_sims.argsort()[::-1]
        best_idx = ranked_indices[0]
        best_score = float(blended_sims[best_idx])

        # Gather alternative suggestions with moderate scores
        alternatives = [
            self.faqs[i]["question"]
            for i in ranked_indices[1:top_k + 1]
            if blended_sims[i] >= 0.12
        ]

        if best_score < self.threshold:
            return None, best_score, alternatives

        return self.faqs[best_idx], best_score, alternatives

    def generate_response(self, user_query: str) -> Dict:
        """
        Generates structured response containing answer, matched question, and metadata.
        Handles common conversational intents (greetings, gratitude, farewell, help)
        as well as TF-IDF FAQ similarity matching.
        """
        normalized = re.sub(r"[^a-zA-Z0-9\s]", "", user_query.strip().lower())
        words = set(normalized.split())

        # 1. Conversational Intent Handling
        greetings = {"hi", "hello", "hey", "hola", "greetings", "good morning", "good afternoon", "good evening", "howdy"}
        gratitude = {"thanks", "thank you", "thx", "appreciate it", "many thanks"}
        farewells = {"bye", "goodbye", "see you", "cya", "have a good day", "take care"}
        help_inquiries = {"help", "what can you do", "who are you", "what are you", "commands", "menu"}

        if normalized in greetings or (len(words) == 1 and words.intersection(greetings)):
            return {
                "answer": (
                    "👋 **Hello! Welcome to ShopEase Support.**\n\n"
                    "I am your AI customer support assistant. You can ask me anything about:\n"
                    "- 📦 **Order Tracking & Status**\n"
                    "- 🚚 **Shipping Times & Delivery Fees**\n"
                    "- 🔄 **Returns, Replacements & Refunds**\n"
                    "- 💳 **Payment Methods, COD & Security**\n"
                    "- 🛡️ **Product Warranties & Damaged Items**\n\n"
                    "How can I help you today?"
                ),
                "matched_question": "Greeting (Conversational Intent)",
                "confidence_score": 1.0,
                "alternatives": [
                    "How can I track my order?",
                    "What is your return policy?",
                    "What payment methods do you accept?",
                ],
                "is_confident": True,
            }

        if normalized in gratitude or words.intersection(gratitude):
            return {
                "answer": "You're very welcome! 😊 Please let me know if you have any other questions.",
                "matched_question": "Gratitude (Conversational Intent)",
                "confidence_score": 1.0,
                "alternatives": [],
                "is_confident": True,
            }

        if normalized in farewells or words.intersection(farewells):
            return {
                "answer": "Goodbye! 👋 Thank you for choosing ShopEase. Have a wonderful day!",
                "matched_question": "Farewell (Conversational Intent)",
                "confidence_score": 1.0,
                "alternatives": [],
                "is_confident": True,
            }

        if normalized in help_inquiries or words.intersection(help_inquiries):
            return {
                "answer": (
                    "💡 **How I Can Assist You:**\n\n"
                    "Feel free to ask questions naturally or click any sample in the sidebar:\n"
                    "- *'Where is my order?'*\n"
                    "- *'How do I return a product?'*\n"
                    "- *'What are the delivery charges?'*\n"
                    "- *'Can I cancel an order after placing it?'*"
                ),
                "matched_question": "Help & Guidance (Conversational Intent)",
                "confidence_score": 1.0,
                "alternatives": ["How can I track my order?", "What is your return policy?"],
                "is_confident": True,
            }

        # 2. Vectorized Cosine Similarity Matching
        match, score, alternatives = self.find_match(user_query)

        if match is None:
            return {
                "answer": (
                    "I'm sorry, I couldn't find a confident answer to your question. "
                    "Could you please try rephrasing, or check one of the related topics below? "
                    "You can also contact our support team at **support@shopease.com**."
                ),
                "matched_question": None,
                "confidence_score": score,
                "alternatives": alternatives,
                "is_confident": False,
            }

        return {
            "answer": match["answer"],
            "matched_question": match["question"],
            "confidence_score": score,
            "alternatives": alternatives,
            "is_confident": True,
        }


# ---------------------------------------------------------------------------
# 4. Streamlit Interactive Web Application
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATASET_PATH = BASE_DIR / "faqs.json"


def run_ui() -> None:
    """Renders the Streamlit chat interface and controls."""
    st.set_page_config(
        page_title="ShopEase AI Assistant | FAQ Chatbot",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom CSS for polished interface
    st.markdown(
        """
        <style>
        /* Hide Streamlit default Deploy button, header, and footer */
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}
        .stDeployButton {display: none !important;}
        [data-testid="stToolbar"] {visibility: hidden !important; display: none !important;}
        [data-testid="stDecoration"] {visibility: hidden !important; display: none !important;}
        [data-testid="stHeader"] {visibility: hidden !important; display: none !important;}

        .main-header {
            font-size: 2.1rem;
            font-weight: 700;
            color: #1E3A8A;
            margin-bottom: 0.2rem;
            margin-top: -2rem;
        }
        .sub-caption {
            font-size: 0.95rem;
            color: #4B5563;
            margin-bottom: 1.5rem;
        }
        .meta-box {
            background-color: #F3F4F6;
            border-radius: 8px;
            padding: 6px 12px;
            font-size: 0.85rem;
            color: #374151;
            margin-top: 4px;
            display: inline-block;
        }
        .tag-badge {
            background-color: #E0E7FF;
            color: #3730A3;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    @st.cache_resource(show_spinner=False)
    def load_engine(threshold_val: float) -> FAQChatbotEngine:
        return FAQChatbotEngine(DATASET_PATH, confidence_threshold=threshold_val)

    # --- Sidebar Setup ---
    with st.sidebar:
        st.title("🤖 Chatbot Control")
        st.caption("CodeAlpha AI Internship — Task 2")
        st.divider()

        st.subheader("⚙️ Matcher Settings")
        threshold = st.slider(
            "Confidence Threshold",
            min_value=0.10,
            max_value=0.70,
            value=0.20,
            step=0.05,
            help="Queries with similarity below this value will trigger the fallback response.",
        )

        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.session_state.queued_query = None
            st.rerun()

        st.divider()

        # Load bot instance
        bot = load_engine(threshold)
        bot.threshold = threshold

        st.subheader("💡 Sample Clickable Questions")
        st.caption("Click any question below to test the bot:")
        sample_faqs = [
            "How can I track my order?",
            "What is your return policy?",
            "What payment methods do you accept?",
            "Do you ship internationally?",
            "How do I cancel my order?",
            "Are the products authentic and original?",
        ]

        for sample_q in sample_faqs:
            if st.button(f"👉 {sample_q}", key=f"side_{sample_q}", use_container_width=True):
                st.session_state.queued_query = sample_q
                st.rerun()

        st.divider()
        with st.expander(f"📚 Knowledge Base ({len(bot.faqs)} FAQs)"):
            st.write(f"**Domain:** {bot.topic}")
            for item in bot.faqs:
                st.markdown(f"**Q:** {item['question']}")
                st.caption(f"A: {item['answer']}")
                st.markdown("---")

    # --- Main Chat UI ---
    st.markdown('<div class="main-header">🤖 ShopEase Customer Support</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-caption">'
        'Ask any question regarding orders, shipping, returns, refunds, payments, and account management.'
        '</div>',
        unsafe_allow_html=True,
    )

    # Initialize chat session history
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "👋 Hello! Welcome to **ShopEase Support**. "
                    "How may I assist you with your orders, shipping, payments, or returns today?"
                ),
                "meta": None,
            }
        ]

    if "queued_query" not in st.session_state:
        st.session_state.queued_query = None

    def submit_query(user_text: str):
        """Processes user query, queries engine, and saves to session history."""
        if not user_text or not user_text.strip():
            return
        st.session_state.messages.append({"role": "user", "content": user_text, "meta": None})
        response_data = bot.generate_response(user_text)
        st.session_state.messages.append({
            "role": "assistant",
            "content": response_data["answer"],
            "meta": response_data,
        })

    # Handle clicked sample question from sidebar
    if st.session_state.queued_query:
        active_q = st.session_state.queued_query
        st.session_state.queued_query = None
        submit_query(active_q)

    # Render chat transcript
    for msg in st.session_state.messages:
        avatar_icon = "👤" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar_icon):
            st.markdown(msg["content"])

    # Input field for user queries
    if user_input := st.chat_input("Type your question here (e.g., 'How do I return my order?')..."):
        submit_query(user_input)
        st.rerun()


if __name__ == "__main__":
    run_ui()
