# main.py
# This is the main entry point for the FastAPI application.

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from langdetect import detect, DetectorFactory # For language detection in main

# Set seed for langdetect to ensure consistent results
DetectorFactory.seed = 0

# Import configurations
from config import (
    OPENAI_API_KEY,
    PINECONE_API_KEY,
    PINECONE_ENVIRONMENT,
    PINECONE_INDEX_NAME,
    BRAVE_API_KEY,
    PINECONE_MAX_WAIT_TIME,
    PINECONE_CHECK_INTERVAL
)

# Import service classes from their new dedicated files
from services.embedding_generator import EmbeddingGenerator
from services.brave_searcher import BraveSearcher
from services.pinecone_manager import PineconeManager
from services.llm_service import LLMService

# Import other necessary libraries that are initialized globally or used in multiple services
from openai import AsyncOpenAI
from sentence_transformers import CrossEncoder

# Initialize OpenAI client globally for version >= 1.0.0 with async capabilities
openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

# Global instances for services
embedding_generator: EmbeddingGenerator = None
brave_searcher: BraveSearcher = None
pinecone_manager: PineconeManager = None
llm_service: LLMService = None

# Initialize FastAPI application
app = FastAPI(
    title="Market Data LLM Assistant",
    description="An API to scrape market data, embed it, and query it using an LLM.",
    version="0.0.1"
)

# Serve static files (HTML, CSS, JS) from the 'static' directory
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_root():
    """Serves the static UI (index.html)."""
    return HTMLResponse(content=Path("static/index.html").read_text(), status_code=200)

@app.on_event("startup")
async def startup_event():
    """
    Initializes all necessary services (EmbeddingGenerator, BraveSearcher,
    PineconeManager, LLMService) on application startup.
    """
    global embedding_generator, brave_searcher, pinecone_manager, llm_service

    try:
        # Initialize service instances
        embedding_generator = EmbeddingGenerator(openai_api_key=OPENAI_API_KEY)
        brave_searcher = BraveSearcher(brave_api_key=BRAVE_API_KEY)
        pinecone_manager = PineconeManager(
            api_key=PINECONE_API_KEY,
            environment=PINECONE_ENVIRONMENT,
            index_name=PINECONE_INDEX_NAME
        )
        pinecone_manager.connect_to_index()

        # Initialize the CrossEncoder model
        cross_encoder_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

        # Initialize the LLMService, injecting other service instances
        llm_service = LLMService(
            openai_client=openai_client,
            cross_encoder_model=cross_encoder_model,
            embedding_generator=embedding_generator,
            brave_searcher=brave_searcher,
            pinecone_manager=pinecone_manager
        )
        print("DEBUG: All services initialized.")

    except ValueError as ve:
        print(f"ERROR: Configuration error: {str(ve)}")
        raise HTTPException(status_code=500, detail=f"Configuration error: {str(ve)}. Check your .env file.")
    except Exception as e:
        print(f"ERROR: Failed to initialize services: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to initialize services: {str(e)}. Ensure all API keys are correct and Pinecone index exists."
        )

@app.on_event("shutdown")
async def shutdown_event():
    """Cleans up resources on application shutdown."""
    print("DEBUG: FastAPI application shutting down.")

@app.get("/ask_llm_with_ingestion/")
async def ask_llm_with_ingestion(question: str):
    """
    Combines market data ingestion and LLM querying into a single endpoint.
    First, it attempts to query existing data. If insufficient, it scrapes and
    stores new data relevant to the question, then uses that data to answer.
    """
    # Ensure all services are initialized before proceeding
    if not all([embedding_generator, brave_searcher, pinecone_manager, llm_service]):
        raise HTTPException(status_code=500, detail="Services not fully initialized. Server might be starting up or encountered an error.")

    async def combined_stream_generator():
        yield "Thinking...\n\n"
        try:
            # Detect the language of the incoming question
            try:
                # Langdetect requires at least 20 characters for reliable detection
                if len(question) < 20:
                    input_language = 'en' # Default to English if too short
                    print(f"WARNING: Question too short for reliable language detection ({len(question)} chars). Defaulting to 'en'.")
                else:
                    input_language = detect(question)
                print(f"DEBUG: Detected input language for question: {input_language}")
            except Exception as e:
                print(f"WARNING: Language detection failed for question: {e}. Defaulting to 'en'.")
                input_language = 'en' # Default to English on error


            # Translate the user's query to English for embedding and re-ranking if it's Hindi
            # This is crucial because the embedding model is English-centric.
            question_for_embedding_and_reranking = question
            if input_language == 'hi':
                question_for_embedding_and_reranking = llm_service._translate_to_english(question)
                print(f"DEBUG: Translated Hindi question to English for embedding/reranking: '{question_for_embedding_and_reranking[:50]}...'")

            question_embedding = await embedding_generator.get_embedding(question_for_embedding_and_reranking)

            # First, try to query existing data in Pinecone
            yield "Checking existing knowledge base...\n\n"
            initial_query_results = pinecone_manager.query_index(question_embedding)
            # FIX: Await the coroutine here
            context = await llm_service.retrieve_and_rerank_context(question_for_embedding_and_reranking, initial_query_results)

            # Determine if new ingestion is needed based on initial query results
            if "No relevant market data found" in context or not initial_query_results.matches:
                yield "No sufficient relevant data found in knowledge base. Ingesting new market data...\n\n"

                # Perform ingestion with the ORIGINAL user question (no translation for search query)
                stored_count = await llm_service._ingest_and_upsert_data(question)
                yield f"Ingested {stored_count} relevant items.\n\n"

                # Wait for Pinecone to index the newly upserted vectors
                await pinecone_manager.wait_for_indexing(stored_count, PINECONE_MAX_WAIT_TIME, PINECONE_CHECK_INTERVAL)

                # Re-query Pinecone after ingestion to get the newly added relevant context
                final_query_results = pinecone_manager.query_index(question_embedding)
                # FIX: Await the coroutine here as well
                context = await llm_service.retrieve_and_rerank_context(question_for_embedding_and_reranking, final_query_results)
                yield "Using newly ingested data to answer your question...\n\n"
            else:
                # Relevant data found, use it directly
                yield "Found relevant data in knowledge base. Using existing data to answer your question...\n\n"

            # Generate and stream the LLM response using the determined context
            # Pass the original question (not translated) and input_language to the LLMService
            async for chunk in llm_service.generate_response_stream(question, context, input_language):
                yield chunk

        except HTTPException as e:
            yield f"Error during combined operation: {e.detail}\n"
            print(f"ERROR: HTTPException during combined operation: {e.detail}")
        except Exception as e:
            yield f"An unexpected error occurred: {str(e)}\n"
            print(f"ERROR: Unexpected error during combined operation: {str(e)}")

    return StreamingResponse(combined_stream_generator(), media_type="text/plain")

@app.post("/clear_pinecone_index/")
async def clear_pinecone_index_endpoint():
    """
    Endpoint to clear all vectors from the Pinecone index.
    This is useful for starting fresh or managing data.
    """
    if not pinecone_manager:
        raise HTTPException(status_code=500, detail="Pinecone manager not initialized.")

    try:
        pinecone_manager.clear_index()
        return {"message": f"Successfully cleared all vectors from Pinecone index '{PINECONE_INDEX_NAME}'."}
    except Exception as e:
        print(f"ERROR: Failed to clear Pinecone index: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear Pinecone index: {str(e)}"
        )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

