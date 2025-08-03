# config.py
# This file handles environment variable loading and defines global constants.

import os
from dotenv import load_dotenv
from pathlib import Path
import tiktoken

# Load environment variables from .env file
env_path = Path('.') / '.env'
print(f"DEBUG: Attempting to load .env from: {env_path.resolve()}")
load_dotenv(dotenv_path=env_path)

# Brave search params
MAX_SCRAPED_SOURCES = 30
MAX_PAGES = 3
MAX_ITEMS_PER_DOMAIN = 1

# Retrieve API keys from environment variables
BRAVE_API_KEY = os.getenv("BRAVE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Hardcode Pinecone Environment directly in the script
PINECONE_ENVIRONMENT = "us-east-1"
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "market-data-index")

# OpenAI Model Definitions
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o")
OPENAI_EMBEDDING_MODEL = "text-embedding-ada-002"

# Get the tokenizer for 'cl100k_base' which is used by 'text-embedding-ada-002'
encoding = tiktoken.get_encoding("cl100k_base")

# Define maximum token limits for content processing
MAX_WEBPAGE_CONTENT_TOKENS = 1000
MAX_EMBEDDING_TOKENS = 8000
MAX_RERANKED_CONTEXT_ITEMS = 10 # Number of top re-ranked items to send to LLM

# Pinecone indexing wait constants
PINECONE_MAX_WAIT_TIME = 30  # seconds
PINECONE_CHECK_INTERVAL = 1   # seconds

# --- Re-ranking Weight Constants (NEW) ---
# These weights determine the importance of each scoring component in the final combined score.
# Adjust these values to fine-tune your re-ranking logic.
# Ensure the sum of these weights is 1.0 for easier interpretation, though not strictly required.
W_RELEVANCE = float(os.getenv("W_RELEVANCE", 0.5450))      # Weight for semantic relevance (cross-encoder)
W_SENTIMENT = float(os.getenv("W_SENTIMENT", 0.1248))      # Weight for sentiment (FinBERT)
W_TIME_DECAY = float(os.getenv("W_TIME_DECAY", 0.2814))    # Weight for recency of information
W_IMPACT = float(os.getenv("W_IMPACT", 0.0488))            # Weight for keyword impact and source credibility

# Define source credibility weights (can be moved to config.py if desired)
SOURCE_CREDIBILITY_WEIGHTS = {
    "moneycontrol.com": 0.9,
    "economictimes.indiatimes.com": 0.9,
    "business-standard.com": 0.85,
    "livemint.com": 0.85,
    "cnbctv18.com": 0.8,
    "bloombergquint.com": 0.8,
    "financialexpress.com": 0.8,
    "screener.in": 0.95,
    "trendlyne.com": 0.9,
    "investing.com": 0.7,
    "tradingview.com": 0.7,
    "valueresearchonline.com": 0.8,
    "bloomberg.com": 0.95,
    "reuters.com": 0.95,
    "wsj.com": 0.9,
    "finance.yahoo.com": 0.7,
    "default": 0.5 # Default credibility for unknown sources
}

# Define impact keywords (can be moved to config.py if desired)
IMPACT_KEYWORDS = [
    "price change", "rating downgrade", "layoffs", "policy changes",
    "acquisition", "merger", "earnings surprise", "bankruptcy",
    "restructuring", "dividend cut", "share buyback", "new product launch",
    "regulatory approval", "legal dispute", "fraud", "scandal",
    "inflation", "recession", "interest rate", "gdp growth", "unemployment"
]

# --- Debugging Print Statements (uncomment to enable) ---
# print(f"DEBUG: BRAVE_API_KEY loaded: {'*' * len(BRAVE_API_KEY) if BRAVE_API_KEY else 'None'}")
# print(f"DEBUG: OPENAI_API_KEY loaded: {'*' * len(OPENAI_API_KEY) if OPENAI_API_KEY else 'None'}")
# print(f"DEBUG: PINECONE_API_KEY loaded: {'*' * len(PINECONE_API_KEY) if PINECONE_API_KEY else 'None'}")
# print(f"DEBUG: PINECONE_ENVIRONMENT loaded: {PINECONE_ENVIRONMENT if PINECONE_ENVIRONMENT else 'None'}")
# print(f"DEBUG: PINECONE_INDEX_NAME: {PINECONE_INDEX_NAME}")
# print(f"DEBUG: OPENAI_CHAT_MODEL: {OPENAI_CHAT_MODEL}")
# print(f"DEBUG: Re-ranking Weights - Relevance: {W_RELEVANCE}, Sentiment: {W_SENTIMENT}, Time Decay: {W_TIME_DECAY}, Impact: {W_IMPACT}")
# ---------------------------------------------------------
