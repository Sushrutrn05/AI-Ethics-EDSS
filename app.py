from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ollama
import webbrowser
import threading

app = Flask(__name__)

# =====================================================
# STEP 1: ETHICAL KNOWLEDGE CORPUS (FOR ML + RAG)
# =====================================================

ethical_texts = [
    "User data privacy and informed consent",
    "AI bias and fairness in decision making",
    "Employee monitoring and workplace surveillance",
    "Corporate governance and accountability",
    "Safety risks in autonomous systems",
    "Transparency and explainability in AI systems",
    "Environmental and social responsibility in technology",
    "Misuse and abuse of artificial intelligence"
]

ethical_labels = [
    "privacy",
    "fairness",
    "privacy",
    "governance",
    "safety",
    "transparency",
    "responsibility",
    "misuse"
]

# =====================================================
# STEP 2: TF-IDF VECTOR SPACE (FIT ONCE)
# =====================================================

vectorizer = TfidfVectorizer(stop_words="english")
text_vectors = vectorizer.fit_transform(ethical_texts)

# =====================================================
# STEP 3: ML CLASSIFIER
# =====================================================

def classify_ethics(user_input, threshold=0.25):
    user_vector = vectorizer.transform([user_input])
    similarity_scores = cosine_similarity(user_vector, text_vectors)[0]

    max_score = similarity_scores.max()

    if max_score < threshold:
        return None, max_score

    best_index = similarity_scores.argmax()
    return ethical_labels[best_index], max_score

# =====================================================
# STEP 4: RAG – LOAD KNOWLEDGE BASE
# =====================================================

def load_knowledge():
    try:
        with open("data/ethics_knowledge.txt", "r", encoding="utf-8") as f:
            ethics = f.read()
        with open("data/leadership_knowledge.txt", "r", encoding="utf-8") as f:
            leadership = f.read()
    except FileNotFoundError:
        ethics = "General AI ethics principles: fairness, accountability, transparency, privacy."
        leadership = "Leadership styles influence ethical decision making."
    return ethics, leadership

# =====================================================
# STEP 5: LOCAL LLM (OLLAMA – PHI)
# =====================================================

def llm_reasoning(dilemma, category, leadership_style):
    ethics_context, leadership_context = load_knowledge()

    prompt = f"""
You are an AI Ethical Decision Support System.

Ethical Category: {category}
Leadership Style: {leadership_style}

Ethics Knowledge:
{ethics_context}

Leadership Knowledge:
{leadership_context}

User Dilemma:
{dilemma}

Provide a structured response with:
1. Ethical analysis
2. Risks involved
3. Recommended ethical action
4. Leadership-based guidance
"""

    response = ollama.chat(
        model="phi",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]

# =====================================================
# STEP 6: FLASK ROUTE
# =====================================================

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        dilemma = request.form["dilemma"]
        leadership = request.form["leadership"]

        category, confidence = classify_ethics(dilemma)

        # Reject non-ethical inputs (e.g., "hi")
        if category is None:
            result = (
                "<b>Input Not Recognized as an Ethical Dilemma.</b><br><br>"
                "Please enter a scenario involving ethical concerns such as "
                "privacy, fairness, safety, governance, or AI misuse."
            )
            return render_template("index.html", result=result)

        # Generate LLM reasoning
        explanation = llm_reasoning(dilemma, category, leadership)

        result = f"""
        <b>Ethical Category:</b> {category}<br><br>
        <b>LLM-Based Ethical Reasoning:</b><br>
        <pre style="white-space: pre-wrap;">{explanation}</pre>
        """

    return render_template("index.html", result=result)

# =====================================================
# RUN APP
# ====================================================

def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")

if __name__ == "__main__":
    threading.Timer(1, open_browser).start()
    app.run(debug=True, use_reloader=False)


