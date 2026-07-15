"""
FAQ Chatbot
-----------
Matches a user's question against a dataset of FAQs using TF-IDF
vectorization + cosine similarity, after a lightweight preprocessing step
(lowercasing, punctuation stripping, stopword removal).

Run:
    python chatbot.py
"""

import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).parent / "faq_data.json"
SIMILARITY_THRESHOLD = 0.25  # below this, we admit we're not confident

# Hand-picked stopword list so this runs with zero external downloads
# (no nltk.download() or spaCy model needed). Swap in
# nltk.corpus.stopwords.words('english') if you have that corpus locally.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "i", "you", "he", "she",
    "it", "we", "they", "me", "him", "her", "us", "them", "my", "your",
    "his", "its", "our", "their", "this", "that", "these", "those", "to",
    "of", "in", "on", "at", "for", "with", "about", "as", "by", "from",
    "and", "or", "but", "if", "so", "than", "then", "there", "here",
    "can", "could", "will", "would", "should", "may", "might", "must",
    "what", "when", "where", "why", "how", "which", "who", "whom",
}

SMALL_TALK = {
    ("hi", "hello", "hey", "hiya", "howdy"):
        "Hi there! I can help with questions about orders, shipping, returns, payments, your account, or our products. What do you need?",
    ("bye", "goodbye", "see you", "later"):
        "Goodbye! Feel free to come back anytime you have a question.",
    ("thanks", "thank you", "thx", "appreciate it"):
        "You're welcome! Is there anything else I can help with?",
}


def preprocess(text: str) -> str:
    """Lowercase, strip punctuation, drop stopwords."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [t for t in text.split() if t and t not in STOPWORDS]
    return " ".join(tokens)


def check_small_talk(user_text: str):
    cleaned = user_text.lower().strip().strip("!.? ")
    for phrases, response in SMALL_TALK.items():
        if cleaned in phrases:
            return response
    return None


class FAQChatbot:
    def __init__(self, data_path: Path = DATA_PATH):
        with open(data_path, "r", encoding="utf-8") as f:
            self.faqs = json.load(f)

        self.questions = [faq["question"] for faq in self.faqs]
        self.cleaned_questions = [preprocess(q) for q in self.questions]

        # ngram_range=(1,2) also captures short phrases like "return policy"
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.question_vectors = self.vectorizer.fit_transform(self.cleaned_questions)

    def get_response(self, user_text: str, top_k: int = 3):
        small_talk_reply = check_small_talk(user_text)
        if small_talk_reply:
            return {"answer": small_talk_reply, "matched_question": None, "score": 1.0}

        cleaned = preprocess(user_text)
        if not cleaned:
            return {"answer": "I didn't quite catch a question there — could you rephrase?",
                    "matched_question": None, "score": 0.0}

        user_vector = self.vectorizer.transform([cleaned])
        similarities = cosine_similarity(user_vector, self.question_vectors)[0]
        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        if best_score < SIMILARITY_THRESHOLD:
            ranked = similarities.argsort()[::-1][:top_k]
            suggestions = [self.questions[i] for i in ranked]
            return {
                "answer": ("I'm not confident I have the right answer for that. "
                           "Did you mean one of these?\n  - " + "\n  - ".join(suggestions)),
                "matched_question": None,
                "score": float(best_score),
            }

        return {
            "answer": self.faqs[best_idx]["answer"],
            "matched_question": self.questions[best_idx],
            "score": float(best_score),
        }


def run_cli():
    bot = FAQChatbot()
    print("=" * 60)
    print(" FAQ Support Bot — type 'exit' or 'quit' to leave")
    print("=" * 60)
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Bot: Goodbye!")
            break
        if not user_input:
            continue

        result = bot.get_response(user_input)
        print(f"Bot: {result['answer']}")


if __name__ == "__main__":
    run_cli()