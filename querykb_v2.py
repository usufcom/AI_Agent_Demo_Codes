"""
RAG Knowledge Base Query Interface - Native Implementation

This module provides a query interface for the native vector store created by
VectorStore_v2.py. It implements cosine similarity search and question answering
using local embedding/LLM models or OpenAI-compatible APIs.

Features:
- Native vector store loading from JSON files
- Cosine similarity search for document retrieval
- OpenAI integration for embeddings and response generation
- Context-aware question answering
- Comprehensive error handling and logging

Author: Usuf Com
Contact: usufcom20@gmail.com
Website: www.djamai.com
LinkedIn: https://www.linkedin.com/in/usufcom
Date: 2024
"""

import os
import json
from dotenv import load_dotenv
import numpy as np
from openai import OpenAI
import requests
from typing import Callable, Optional


class RAG:
    """
    Native RAG system for querying vector stores with cosine similarity.
    
    This class provides a complete query interface for native vector stores,
    implementing cosine similarity search and AI-powered question answering
    without external dependencies.
    
    Attributes:
        api_key (str): API key when using API embeddings or chat completions
        client (OpenAI | None): OpenAI client when using API models
        local_embedder: Optional local SentenceTransformer-compatible embedder
        local_llm: Optional local llama-cpp-compatible chat model
        vector_store (list): Loaded vector store with embeddings and metadata
    """
    
    def __init__(self, vector_store_path=None, api_provider: str = 'openrouter', api_key: str = None, embedding_model: str = "openai/text-embedding-3-small", chat_model: str = "google/gemini-2.5-flash", local_embedder=None, local_llm=None):
        """
        Initialize the native RAG query system.
        
        Args:
            vector_store_path (str): Path to the JSON file containing the vector store
            api_provider (str): The API provider, 'openai' or 'openrouter'.
            api_key (str): API key for the provider. If None, it's loaded from .env.
            embedding_model (str): The model for query embeddings.
            chat_model (str): The model for generating answers.
            local_embedder: Optional local embedder for query vectors.
            local_llm: Optional local chat model for answer generation. Providing both
                local models removes the requirement for API credentials.
        """
        self.api_provider = api_provider
        self.api_key = api_key
        self.client = None
        self.local_embedder = local_embedder
        self.local_llm = local_llm
        if local_embedder is None or local_llm is None:
            load_dotenv()
            if api_key is None:
                if api_provider == 'openai':
                    api_key = os.getenv("OPENAI_API_KEY")
                elif api_provider == 'openrouter':
                    api_key = os.getenv("OPENROUTER_API_KEY")

            if not api_key:
                raise ValueError(f"API key for {api_provider} not found. Please provide it or set it in your .env file.")

            self.api_key = api_key
            if api_provider == 'openai':
                self.client = OpenAI(api_key=api_key)
            elif api_provider == 'openrouter':
                self.client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
            else:
                raise ValueError("Unsupported API provider. Choose 'openai' or 'openrouter'.")
        self.embedding_model = embedding_model
        self.chat_model = chat_model
        self.vector_store = None
        
        # Load vector store if path is provided
        if vector_store_path:
            self.vector_store = self.load_vector_store_local(vector_store_path)

    def load_vector_store_local(self, vector_store_path):
        """
        Load stored embeddings and metadata from a JSON file.
        
        This method loads a previously created vector store from a JSON file
        containing embeddings, text chunks, and metadata.
        
        Args:
            vector_store_path (str): Path to the JSON file containing the vector store
        
        Returns:
            list: Vector store data with embeddings, text, and metadata
        
        Note:
            The JSON file should contain a list of dictionaries, each with
            'text', 'embedding', and 'metadata' keys.
        """
        # Load vector store from JSON file
        with open(vector_store_path, 'r', encoding="utf-8") as f:
            vector_store = json.load(f)
        return vector_store

    def _create_embedding(self, text):
        """
        Create an embedding for text using the configured provider.
        """
        if self.local_embedder is not None:
            if self.embedding_model.startswith("intfloat/multilingual-e5"):
                text = f"query: {text}"
            vector = self.local_embedder.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )
            return np.asarray(vector).tolist()

        if self.api_provider == 'openrouter':
            response = requests.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "Referer": "https://home.djamai.com",
                    "X-OpenRouter-Title": "DjamAI Stage"
                },
                json={
                    "model": self.embedding_model,
                    "input": [text]
                }
            )
            response.raise_for_status()
            return response.json()["data"][0]["embedding"]

        return self.client.embeddings.create(
            model=self.embedding_model,
            input=[text]
        ).data[0].embedding

    @staticmethod
    def cosine_similarity(a, b):
        """
        Compute cosine similarity between two vectors.
        
        Cosine similarity measures the cosine of the angle between two vectors,
        providing a value between -1 and 1, where 1 indicates identical vectors.
        
        Args:
            a (list or np.array): First vector
            b (list or np.array): Second vector
        
        Returns:
            float: Cosine similarity score between 0 and 1
        
        Note:
            This is a standard similarity metric for comparing embedding vectors.
            Higher values indicate more similar content.
        """
        # Convert inputs to numpy arrays for efficient computation
        a, b = np.array(a), np.array(b)
        
        # Compute cosine similarity: dot product / (norm_a * norm_b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def search(self, query, top_k=3, progress_callback: Optional[Callable[[str], None]] = None):
        """
        Perform similarity search to find the most relevant documents.
        
        This method:
        1. Creates an embedding for the query text
        2. Computes cosine similarity with all stored embeddings
        3. Returns the top-k most similar documents
        
        Args:
            query (str): The search query
            top_k (int): Number of most similar documents to return (default: 3)
        
        Returns:
            list: List of tuples (similarity_score, text, metadata) sorted by similarity
        
        Raises:
            ValueError: If vector store is not loaded
        
        Note:
            Higher top_k values provide more context but may include less relevant
            documents. The similarity scores can be used to filter results.
        """
        # Check if vector store is loaded
        if not self.vector_store:
            raise ValueError("❌ Vectorstore not loaded.")

        if progress_callback:
            progress_callback("Embedding the question locally.")
        query_emb = self._create_embedding(query)

        # Compute similarity scores for all documents
        if progress_callback:
            progress_callback("Comparing the question embedding with document chunks.")
        similarities = []
        for item in self.vector_store:
            # Calculate cosine similarity between query and document embeddings
            score = self.cosine_similarity(query_emb, item["embedding"])
            
            # Store similarity score, text, and metadata
            similarities.append((
                score, 
                item["text"], 
                item.get("metadata", {})
            ))

        # Sort by similarity score (highest first) and return top-k results
        similarities.sort(key=lambda x: x[0], reverse=True)
        return similarities[:top_k]

    def askAI(self, query, system_prompt, k=5, progress_callback: Optional[Callable[[str], None]] = None):
        """
        Ask a question and get an AI-generated response based on the knowledge base.
        
        This method implements the complete RAG pipeline:
        1. Retrieve the most relevant document chunks using cosine similarity
        2. Combine retrieved chunks into context
        3. Send context and query to OpenAI for response generation
        
        Args:
            query (str): The question to ask
            system_prompt (str): System prompt to guide the AI's response style and behavior
            k (int): Number of most similar chunks to retrieve (default: 5)
        
        Returns:
            tuple: (AI_response, retrieved_context)
        
        Raises:
            ValueError: If vector store is not loaded
        
        Note:
            The system_prompt should provide instructions on how the AI should respond
            based on the retrieved context. The retrieved_context can be used for
            debugging or transparency purposes. Higher k values provide more context
            but may lead to less focused responses.
        """
        # Check if vector store is loaded
        if not self.vector_store:
            raise ValueError("❌ Vectorstore not loaded. Call load_vector_store_local() first.")

        # Step 1: Retrieve the most relevant document chunks
        if progress_callback:
            progress_callback("Searching the local vector store.")
        retrieved_docs = self.search(query, top_k=k, progress_callback=progress_callback)
        
        # Step 2: Combine retrieved chunks into context
        if progress_callback:
            progress_callback(f"Assembling context from {len(retrieved_docs)} retrieved chunk(s).")
        context_parts = []
        for _, text, metadata in retrieved_docs:
            source_details = [str(metadata.get("source", "unknown source"))]
            for key in ("page", "sheet", "table_index", "sheet_index"):
                if key in metadata:
                    source_details.append(f"{key}: {metadata[key]}")
            context_parts.append(f"[Source: {', '.join(source_details)}]\n{text}")
        context = "\n\n".join(context_parts)

        # Step 3: Build the complete prompt with system instructions and context
        prompt = (
            f"{system_prompt}\n\n"
            f"Here are the documents (knowledgebase) you need:\n\n{context}\n\n"
        )

        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": query}
        ]

        if self.local_llm is not None:
            if progress_callback:
                progress_callback("Generating the answer with the local LLM.")
            response = self.local_llm.create_chat_completion(
                messages=messages,
                temperature=0.2,
                max_tokens=256
            )
            ai_text = response["choices"][0]["message"]["content"].strip()
        elif self.api_provider == 'openrouter':
            if progress_callback:
                progress_callback("Generating the answer with the OpenRouter model.")
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "Referer": "https://home.djamai.com",  # Your site URL
                    "X-OpenRouter-Title": "DjamAI Stage"   # Your App Name
                },
                json={
                    "model": self.chat_model,
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": 4096
                }
            )
            response.raise_for_status()
            response_data = response.json()
            ai_text = response_data["choices"][0]["message"]["content"].strip()
        else:
            if progress_callback:
                progress_callback("Generating the answer with the OpenAI model.")
            response = self.client.chat.completions.create(
                model=self.chat_model,
                messages=messages
            )
            ai_text = response.choices[0].message.content.strip()

        return ai_text, context
