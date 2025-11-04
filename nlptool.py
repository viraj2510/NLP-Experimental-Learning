# Mini NLP Tool: Text Analyzer
# Author: Viraj, Amrantanshu
# Course Outcome: CO IV

# --- Import libraries ---
import nltk
import spacy
from textblob import TextBlob

# Download necessary resources (only first time)
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')

# Load SpaCy model for NER
nlp = spacy.load("en_core_web_sm")

# --- Function Definitions ---
def tokenize_text(text):
    """Tokenizes input text into words"""
    tokens = nltk.word_tokenize(text)
    return tokens

def pos_tagging(tokens):
    """Performs Part-of-Speech tagging"""
    tagged = nltk.pos_tag(tokens)
    return tagged

def sentiment_analysis(text):
    """Performs Sentiment Analysis using TextBlob"""
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    sentiment_type = (
        "Positive" if polarity > 0 else
        "Negative" if polarity < 0 else
        "Neutral"
    )
    return sentiment_type, polarity, subjectivity

def named_entity_recognition(text):
    """Extracts named entities using SpaCy"""
    doc = nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    return entities

# --- Main Program ---
if __name__ == "__main__":
    print("===== Mini NLP Tool: Text Analyzer =====")
    user_input = input("Enter a sentence or paragraph: ")

    # Tokenization
    tokens = tokenize_text(user_input)
    print("\n🔹 Tokens:")
    print(tokens)

    # POS Tagging
    tagged = pos_tagging(tokens)
    print("\n🔹 Part-of-Speech Tags:")
    print(tagged)

    # Sentiment Analysis
    sentiment_type, polarity, subjectivity = sentiment_analysis(user_input)
    print("\n🔹 Sentiment Analysis:")
    print(f"Sentiment: {sentiment_type}")
    print(f"Polarity: {polarity:.2f}, Subjectivity: {subjectivity:.2f}")

    # Named Entity Recognition
    entities = named_entity_recognition(user_input)
    print("\n🔹 Named Entities:")
    if entities:
        for ent, label in entities:
            print(f"{ent} --> {label}")
    else:
        print("No named entities found.")
