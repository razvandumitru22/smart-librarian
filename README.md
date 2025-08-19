# Smart Librarian

A Python chatbot that uses OpenAI and ChromaDB to search for books by topic and return summaries. Users can query for books, and the app retrieves the best match using vector search, then provides a summary via an LLM tool call.

## Features

- Search for books by topic or keywords
- Retrieves best match using vector embeddings (ChromaDB + OpenAI)
- Returns book title and summary using an LLM function call
- Streamlit UI for easy interaction

## Setup

1. **Install dependencies**
    `pip install -r requirements.txt`

2. **Set your OpenAI API key**  
   Create a `.env` file in the project root:`OPENAI_API_KEY="your_openai_api_key"`

3. **Usage**
    `streamlit run chatbot.py`

