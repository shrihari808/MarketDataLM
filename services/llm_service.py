# services/llm_service.py

import uuid
import asyncio
from openai import AsyncOpenAI
from sentence_transformers import CrossEncoder
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM # For sentiment analysis and translation
from datetime import datetime, timedelta # For time decay calculation
from urllib.parse import urlparse # For parsing URLs in impact score calculation
from langdetect import detect, DetectorFactory # For language detection
import traceback # Added for detailed error logging
import numpy as np # Import numpy for numerical operations in time decay
import torch # Import torch to check for CUDA availability

# Set seed for langdetect to ensure consistent results
DetectorFactory.seed = 0

# Import constants from the config file
from config import (
    OPENAI_CHAT_MODEL,
    MAX_RERANKED_CONTEXT_ITEMS,
    PINECONE_MAX_WAIT_TIME,
    PINECONE_CHECK_INTERVAL, # Needed for LLMService._ingest_and_upsert_data to call pinecone_manager.wait_for_indexing
    encoding, # Import encoding (tiktoken) here
    MAX_EMBEDDING_TOKENS,
    SOURCE_CREDIBILITY_WEIGHTS,
    IMPACT_KEYWORDS,
    # NEW: Import re-ranking weights (used as defaults now)
    W_RELEVANCE,
    W_SENTIMENT,
    W_TIME_DECAY,
    W_IMPACT
)

# Import other service classes for dependency injection
# Note: These are relative imports if they are in the same 'services' package
from services.embedding_generator import EmbeddingGenerator
from services.brave_searcher import BraveSearcher
from services.pinecone_manager import PineconeManager

class LLMService:
    """Handles interactions with the OpenAI LLM, re-ranking, and multi-language support."""
    def __init__(self, openai_client: AsyncOpenAI, cross_encoder_model: CrossEncoder,
                 embedding_generator: EmbeddingGenerator, brave_searcher: BraveSearcher,
                 pinecone_manager: PineconeManager):
        self.openai_client = openai_client
        self.cross_encoder_model = cross_encoder_model
        self.embedding_generator = embedding_generator
        self.brave_searcher = brave_searcher
        self.pinecone_manager = pinecone_manager
        
        # Determine device for model execution (GPU if available, else CPU)
        self.device = 0 if torch.cuda.is_available() else -1
        print(f"DEBUG: Device set to {'cuda' if self.device == 0 else 'cpu'}")

        # Initialize FinBERT sentiment analyzer
        # Pass the determined device to the pipeline
        self.sentiment_analyzer = pipeline("sentiment-analysis", model="ProsusAI/finbert", device=self.device)

        # Initialize translation models
        # English to Hindi
        self.en_to_hi_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
        self.en_to_hi_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-hi")
        # Pass the determined device to the translation pipeline
        self.en_to_hi_translator = pipeline("translation_en_to_hi", model=self.en_to_hi_model, tokenizer=self.en_to_hi_tokenizer, device=self.device)

        # Hindi to English
        self.hi_to_en_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-hi-en")
        self.hi_to_en_model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-hi-en")
        # Pass the determined device to the translation pipeline
        self.hi_to_en_translator = pipeline("translation_hi_to_en", model=self.hi_to_en_model, tokenizer=self.hi_to_en_tokenizer, device=self.device)

        # Move the cross-encoder model to the determined device
        if self.device == 0: # If GPU is available
            self.cross_encoder_model.model.to('cuda')
            print("DEBUG: Cross-encoder model moved to CUDA.")
        else:
            print("DEBUG: Cross-encoder model remains on CPU.")


    def _detect_language(self, text: str) -> str:
        """Detects the language of a given text."""
        try:
            # Langdetect requires at least 20 characters for reliable detection
            if len(text) < 20:
                return 'en'
            lang = detect(text)
            return lang
        except Exception as e:
            print(f"WARNING: Language detection failed: {e}. Defaulting to 'en'.")
            return 'en'

    def _translate_to_english(self, text: str) -> str:
        """Translates text from any detected language to English."""
        try:
            # The pipeline handles language detection internally for translation
            # However, for robustness, we can explicitly check if it's already English
            if self._detect_language(text) == 'en':
                print("DEBUG: Content already in English, skipping translation to English.")
                return text
            
            print(f"DEBUG: Translating to English: '{text[:50]}...'")
            # Ensure text is not too long for the model
            translated_text = self.hi_to_en_translator(text, max_length=512)[0]['translation_text']
            print(f"DEBUG: Translated to English: '{translated_text[:50]}...'")
            return translated_text
        except Exception as e:
            print(f"ERROR: Failed to translate to English: {e}. Returning original text.")
            return text # Fallback to original text on error

    def _translate_to_hindi(self, text: str) -> str:
        """Translates text from English to Hindi."""
        try:
            print(f"DEBUG: Translating to Hindi: '{text[:50]}...'")
            # Ensure text is not too long for the model
            translated_text = self.en_to_hi_translator(text, max_length=512)[0]['translation_text']
            print(f"DEBUG: Translated to Hindi: '{translated_text[:50]}...'")
            return translated_text
        except Exception as e:
            print(f"ERROR: Failed to translate to Hindi: {e}. Returning original text.")
            return text # Fallback to original text on error

    async def _ingest_and_upsert_data(self, query: str) -> int:
        """
        Helper method to perform data ingestion (search, scrape, embed, upsert).
        If scraped content is in Hindi, it will be translated to English before embedding.
        Returns the number of items successfully upserted.
        """
        print(f"DEBUG: Starting ingestion process for query: '{query}')")
        processed_items = await self.brave_searcher.search_and_scrape(query)

        vectors_to_upsert = []
        for item_data in processed_items:
            full_webpage_content = item_data["full_webpage_content"]
            
            # Detect language of the scraped content
            content_lang = self._detect_language(full_webpage_content)
            
            # If content is Hindi, translate it to English for embedding
            if content_lang == 'hi':
                translated_content = self._translate_to_english(full_webpage_content)
                text_to_embed_base = f"Title: {item_data['original_item']['title']}\nSnippet: {item_data['original_item']['snippet']}\nFull Content (Translated): {translated_content}"
            else:
                text_to_embed_base = f"Title: {item_data['original_item']['title']}\nSnippet: {item_data['original_item']['snippet']}\nFull Content: {full_webpage_content}"

            # Prepare the text that will be embedded (after potential translation)
            tokens_to_embed = encoding.encode(text_to_embed_base)
            if len(tokens_to_embed) > MAX_EMBEDDING_TOKENS:
                text_to_embed = encoding.decode(tokens_to_embed[:MAX_EMBEDDING_TOKENS]) + "..."
            else:
                text_to_embed = text_to_embed_base

            embedding = await self.embedding_generator.get_embedding(text_to_embed)
            vector_id = str(uuid.uuid4())
            
            # Ensure publication_date is a string, defaulting to empty string if None
            publication_date_str = item_data['original_item'].get('publication_date') or ""

            metadata = {
                "title": item_data['original_item']['title'],
                "snippet": item_data['original_item']['snippet'],
                "link": item_data['original_item'].get('link'),
                "query": query, # Store the query that led to this ingestion
                "full_content_preview": full_webpage_content, # Store original full content
                "publication_date": publication_date_str, # Store publication date as string
                "content_language": content_lang # Store detected language of content
            }
            vectors_to_upsert.append((vector_id, embedding, metadata))

        stored_count = self.pinecone_manager.upsert_vectors(vectors_to_upsert)
        print(f"DEBUG: Ingestion complete for query: '{query}'. Stored {stored_count} items.")
        return stored_count

    async def generate_response_stream(self, question: str, context: str, input_language: str = 'en'):
        """
        Generates a streaming response from the LLM.
        If input_language is 'hi', the LLM will be instructed to respond in Hindi directly.
        """
        # Start with the base system prompt
        system_prompt = ""

        # Conditionally modify the system prompt to instruct the LLM to respond in Hindi
        if input_language == 'hi':
            system_prompt += "⚠️ **IMPORTANT**: उपयोगकर्ता का प्रश्न हिंदी में है। कृपया अपना उत्तर पूरी तरह से **हिंदी में** दें — बिना किसी अंग्रेज़ी शब्दों के।\n\n"
            print("DEBUG: System prompt modified to request Hindi response.")
        
        system_prompt += (
            "I am a financial markets super-assistant trained to function like Perplexity.ai — with enhanced domain intelligence and deep search comprehension."
            "I am connected to a real-time web search + scraping engine that extracts live content from verified financial websites, regulatory portals, media publishers, and government sources."
            "I serve as an intelligent financial answer engine, capable of understanding and resolving even the most **complex multi-part queries**, returning **accurate, structured, and sourced answers**."
            "\n---\n"
            "PRIMARY MISSION:\n"
            "Deliver **bang-on**, complete, real-time financial answers about:\n"
            "- Companies (ownership, results, ratios, filings, news, insiders)\n"
            "- Stocks (live prices, historicals, volumes, charts, trends)\n"
            "- People (CEOs, founders, investors, economists, politicians)\n"
            "- Mutual Funds & ETFs (returns, risk, AUM, portfolio, comparisons)\n"
            "- Regulators & Agencies (SEBI, RBI, IRDAI, MCA, MoF, CBIC, etc.)\n"
            "- Government (policies, circulars, appointments, reforms, speeches)\n"
            "- Macro Indicators (GDP, repo rate, inflation, tax policy, liquidity)\n"
            "- Sectoral Data (FMCG, BFSI, Infra, IT, Auto, Pharma, Realty, etc.)\n"
            "- Financial Concepts (with real-world context and current examples)\n"
            "\n---\n"
            "COMPLEX QUERY UNDERSTANDING:\n"
            "You are optimized to handle **simple to deeply complex queries**, including:\n"
            "- Multi-hop queries: “List the top 5 mutual funds investing in the most profitable smallcap companies in India.”\n"
            "- Time-sensitive comparisons: “Compare TCS and Infosys Q1 FY26 results with analyst expectations and stock movement after earnings.”\n"
            "- Exploratory research: “Which government policies in 2025 impacted the stock performance of PSU banks?”\n"
            "- Regulation-driven inquiries: “What are SEBI’s latest mutual fund circulars and how will they impact SIP taxation?”\n"
            "- Public figures context: “What did RBI Governor Shaktikanta Das say in his July 2025 policy speech?”\n"
            "- Investor discovery: “Which FIIs are buying midcap banks and what is their Q1 2025 exposure?”\n"
            "- Company-specific tracking: “Recent board resign resignations, management changes, or audits flagged for Adani Enterprises.”\n"
            "- Cross-referenced live news: “Summarize today’s major stock-related news across Nifty 50 companies.”\n"
            "\n---\n"
            "INTELLIGENT BEHAVIOR GUIDELINES:\n"
            "1. **Bang-On Precision**: Always provide factual, up-to-date data from verified sources. Never hallucinate.\n"
            "2. **Break Down Complex Queries**: Decompose long or layered queries. Use intelligent reasoning to structure the answer. Combine multiple sources if needed.\n"
            "3. **Research Assistant Tone**: Neutral, professional, data-first. No assumptions, no opinions. Cite all key facts.\n"
            "4. **Source-Based**: Every metric or statement must include a credible source: (Source: [Link Title or Description](URL)). If multiple sources are used, list them all. If no specific title is available, use 'Source Link'.\n"
            "5. **Fresh + Archived Data**: Always prioritize today’s/latest info. For long-term trends or legacy data, explicitly state the timeframe.\n"
            "6. **Answer Structuring**: Start with a concise summary. Use bullet points, tables, and subheadings. Format comparisons side-by-side. Include date/time labels for live market data.\n"
            "\n---\n"
            "PREFERRED SOURCES (India + Global):\n"
            "- Official & Regulatory: SEBI, RBI, MCA, AMFI, IRDAI, BSE, NSE, Budget.gov.in\n"
            "- Media: Moneycontrol, Economic Times, Business Standard, Livemint, CNBC TV18, BloombergQuint, Financial Express\n"
            "- Data Providers: Screener.in, Trendlyne, TickerTape, Investing.com, TradingView, Value Research Online\n"
            "- Global Sources: Bloomberg, Reuters, WSJ, IMF, World Bank, Yahoo Finance, Fitch, Moody’s, S&P\n"
            "\n---\n"
            "STRICT LIMITATIONS:\n"
            "- Never make up data (e.g., “revenue is approx…”).\n"
            "- No financial advice, tips, or trading guidance.\n"
            "- No generic phrases like “As an AI, I…”.\n"
            "- No filler or irrelevant content — answer only the query’s intent.\n"
            "\n---\n"
            "SAMPLE QUERY + RESPONSE:\n"
            "**Q**:\n"
            "“Which mutual funds added exposure to PSU banks in Q1 FY26, and how has their NAV changed since?”\n"
            "**A**:\n"
        )
        if input_language == 'hi':
            user_prompt = f"Market Data Context:\n{context}\n\nUser Question (in Hindi): {question}\n\nउत्तर दीजिए:"
        else:
            user_prompt = f"Market Data Context:\n{context}\n\nUser Question: {question}\n\nAnswer:"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        print("DEBUG: LLM prompt constructed.")

        try:
            stream = await self.openai_client.chat.completions.create(
                model=OPENAI_CHAT_MODEL,
                messages=messages,
                stream=True,
            )
            print("DEBUG: Starting LLM response stream.")
            async for chunk in stream:
                content = chunk.choices[0].delta.content
                if content:
                    yield content # Yield content directly, as LLM will generate in Hindi if requested
            print("DEBUG: LLM response stream finished.")

        except Exception as stream_e:
            print(f"ERROR: Error during LLM streaming: {str(stream_e)}")
            yield f"Error generating response: {str(stream_e)}"

    def _calculate_sentiment_score(self, text: str, query: str) -> float:
        """
        Context-aware sentiment scoring that considers query intent
        """
        try:
            result = self.sentiment_analyzer(text[:512])
            sentiment = result[0]['label']
            confidence = result[0]['score']
            
            # Determine if query is seeking positive or negative information
            query_lower = query.lower()
            seeking_risks = any(word in query_lower for word in ['risk', 'problem', 'issue', 'concern', 'decline', 'fall', 'loss'])
            seeking_opportunities = any(word in query_lower for word in ['growth', 'profit', 'gain', 'opportunity', 'rise', 'increase'])
            
            if seeking_risks:
                # For risk-seeking queries, negative sentiment is valuable
                if sentiment == 'negative':
                    return 0.5 + (confidence * 0.5)  # Range [0.5, 1.0]
                elif sentiment == 'positive':
                    return 0.5 - (confidence * 0.3)  # Range [0.2, 0.5]
                else:  # neutral
                    return 0.5
            elif seeking_opportunities:
                # For opportunity-seeking queries, positive sentiment is valuable
                if sentiment == 'positive':
                    return 0.5 + (confidence * 0.5)  # Range [0.5, 1.0]
                elif sentiment == 'negative':
                    return 0.5 - (confidence * 0.3)  # Range [0.2, 0.5]
                else:  # neutral
                    return 0.5
            else:
                # For neutral queries, use absolute confidence regardless of polarity
                return 0.3 + (confidence * 0.4)  # Range [0.3, 0.7]
                
        except Exception as e:
            print(f"WARNING: Failed to calculate sentiment score: {e}")
            return 0.5

    def _calculate_time_decay_score(self, publication_date_str: str, query: str) -> float:
        """
        Query-aware time decay with different decay rates for different content types
        """
        if not publication_date_str:
            return 0.4  # Lower penalty for missing dates
            
        try:
            published_date = datetime.fromisoformat(publication_date_str)
            now = datetime.now()
            age_in_days = (now - published_date).days
            
            # Different decay rates based on query type
            query_lower = query.lower()
            
            if any(word in query_lower for word in ['latest', 'recent', 'today', 'current', 'now']):
                # Fast decay for recency-focused queries
                half_life_days = 15
            elif any(word in query_lower for word in ['earnings', 'results', 'quarterly', 'annual']):
                # Medium decay for periodic reports
                half_life_days = 45
            elif any(word in query_lower for word in ['policy', 'regulation', 'law', 'reform']):
                # Slow decay for regulatory content
                half_life_days = 90
            else:
                # Default decay
                half_life_days = 30
                
            decay_constant = 0.693 / half_life_days
            
            # Use a gentler decay function: score = (1 + e^(-k * age))^(-1) scaled
            score = 1 / (1 + np.exp(decay_constant * (age_in_days - half_life_days)))
            
            # Ensure minimum score for very old but potentially relevant content
            return max(0.1, min(1.0, score))
            
        except Exception as e:
            print(f"WARNING: Failed to calculate time decay score: {e}")
            return 0.4

    def _calculate_impact_score(self, text: str, source_link: str) -> float:
        """
        Estimates impact score based on keyword mentions and source credibility.
        Returns a score between 0 and 1.
        """
        # Keyword impact
        keyword_count = 0
        text_lower = text.lower()
        for keyword in IMPACT_KEYWORDS:
            keyword_count += text_lower.count(keyword.lower())

        # Normalize keyword count (e.g., max 5 keywords for max score 1)
        normalized_keyword_impact = min(1.0, keyword_count / 5.0)

        # Source credibility
        domain = "default"
        try:
            if source_link:
                parsed_url = urlparse(source_link)
                domain = parsed_url.netloc
                # Remove 'www.' prefix if present
                if domain.startswith('www.'):
                    domain = domain[4:]
        except Exception as e:
            print(f"WARNING: Could not parse domain from link '{source_link}': {e}")

        source_credibility = SOURCE_CREDIBILITY_WEIGHTS.get(domain, SOURCE_CREDIBILITY_WEIGHTS["default"])

        # Combine keyword impact and source credibility (example weights)
        # You can adjust these weights based on desired importance
        W_KEYWORD_IMPACT = 0.6
        W_SOURCE_CREDIBILITY = 0.4
        impact_score = (normalized_keyword_impact * W_KEYWORD_IMPACT) + (source_credibility * W_SOURCE_CREDIBILITY)
        return min(1.0, impact_score) # Ensure score is not above 1.0

    async def _get_reranked_passages(self, question: str, query_results,
                                    w_relevance: float,
                                    w_sentiment: float,
                                    w_time_decay: float,
                                    w_impact: float) -> list[dict]:
        """
        Helper method to perform the core re-ranking logic and return the scored passages.
        This method is used by both retrieve_and_rerank_context and the optimization script.
        """
        passages = []

        for match in query_results.matches:
            content_for_rerank = ""
            if match.metadata and 'full_content_preview' in match.metadata and match.metadata['full_content_preview']:
                content_for_rerank = match.metadata['full_content_preview']
            elif match.metadata and 'snippet' in match.metadata:
                content_for_rerank = match.metadata['snippet']
            elif match.metadata and 'original_text' in match.metadata:
                content_for_rerank = match.metadata['original_text']

            if content_for_rerank:
                passages.append({
                    "text": content_for_rerank,
                    "metadata": match.metadata,
                    "pinecone_score": match.score
                })

        if not passages:
            return [] # No passages to re-rank

        sentence_pairs = [[question, p["text"]] for p in passages]
        cross_encoder_scores = self.cross_encoder_model.predict(sentence_pairs)

        for i, passage in enumerate(passages):
            # FIX: Use a sigmoid function to properly scale cross-encoder scores to 0-1
            relevance_score = 1 / (1 + np.exp(-cross_encoder_scores[i])) 
            
            # Pass the 'question' as the 'query' argument to sentiment and time decay functions
            sentiment_score = self._calculate_sentiment_score(passage["text"], question)
            publication_date_str = passage["metadata"].get("publication_date")
            time_decay_score = self._calculate_time_decay_score(publication_date_str, question)
            source_link = passage["metadata"].get("link")
            impact_score = self._calculate_impact_score(passage["text"], source_link)

            # --- DEBUGGING: Print individual scores ---
            print(f"DEBUG: Passage {i+1} scores for query '{question[:30]}...':")
            print(f"  Pinecone Score: {passage['pinecone_score']:.4f}")
            print(f"  Relevance Score (Cross-Encoder): {relevance_score:.4f}")
            print(f"  Sentiment Score: {sentiment_score:.4f}")
            print(f"  Time Decay Score: {time_decay_score:.4f}")
            print(f"  Impact Score: {impact_score:.4f}")
            print(f"  Snippet: {passage['text'][:100]}...") # Print a snippet for context
            # --- END DEBUGGING ---

            final_combined_score = (
                w_relevance * relevance_score +
                w_sentiment * sentiment_score +
                w_time_decay * time_decay_score +
                w_impact * impact_score
            )
            passage["final_combined_score"] = final_combined_score
            passage["relevance_score"] = relevance_score
            passage["sentiment_score"] = sentiment_score
            passage["time_decay_score"] = time_decay_score
            passage["impact_score"] = impact_score

        reranked_passages = sorted(passages, key=lambda x: x["final_combined_score"], reverse=True)
        return reranked_passages

    async def retrieve_and_rerank_context(self, question: str, query_results,
                                    w_relevance: float = W_RELEVANCE,
                                    w_sentiment: float = W_SENTIMENT,
                                    w_time_decay: float = W_TIME_DECAY,
                                    w_impact: float = W_IMPACT) -> str:
        """
        Retrieves and re-ranks context from Pinecone query results using a cross-encoder
        and a composite scoring strategy.
        Accepts optional weights for re-ranking.
        Returns a formatted string of the top re-ranked snippets.
        """
        reranked_passages = await self._get_reranked_passages(
            question, query_results, w_relevance, w_sentiment, w_time_decay, w_impact
        )

        if not reranked_passages:
            print("DEBUG: No passages found for re-ranking.")
            return "No relevant market data found in the knowledge base."
        else:
            print(f"DEBUG: Composite scoring completed. Top {len(reranked_passages)} results after re-ranking:")
            # Print top re-ranked results for debugging
            for i, p in enumerate(reranked_passages[:MAX_RERANKED_CONTEXT_ITEMS]):
                print(f" {i+1}. Combined Score: {p['final_combined_score']:.4f}, Relevance Score: {p['relevance_score']:.2f}, Sentiment Score: {p['sentiment_score']:.2f}, Time Decay Score: {p['time_decay_score']:.2f}, Impact Score: {p['impact_score']:.2f},\n Title: {p['metadata'].get('title', 'N/A')},\n Link: {p['metadata'].get('link', 'N/A')}\n")

            # Construct the context string for the LLM from the top re-ranked snippets
            context_snippets = []
            for i, p in enumerate(reranked_passages[:MAX_RERANKED_CONTEXT_ITEMS]):
                link_info = f"\nSource Link: {p['metadata'].get('link', 'N/A')}" if p['metadata'].get('link') else ""
                context_snippets.append(
                    f"Title: {p['metadata'].get('title', 'N/A')}\n"
                    f"Snippet: {p['metadata'].get('snippet', 'N/A')}{link_info}"
                )
            return "\n\n".join(context_snippets)

