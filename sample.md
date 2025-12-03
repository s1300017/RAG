Retrieval-Augmented Generation (RAG) is a technique for enhancing the accuracy and reliability of generative AI models with facts fetched from external sources.
By connecting an LLM to your private data, RAG allows the model to answer questions based on that specific data, rather than just its training data.
This local RAG setup uses PostgreSQL with pgvector for storage, Sentence-Transformers for embeddings, and llama.cpp for inference.
