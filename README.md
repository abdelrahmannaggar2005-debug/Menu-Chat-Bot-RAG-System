# MenuChatBot: Restaurant Menu Assistant (RAG)

A Retrieval-Augmented Generation (RAG) chatbot that answers customer questions about a restaurant menu using **only** the menu data, with no hallucinated dishes or prices.

## What it does

- Answers questions such as *"What drinks do you have?"*, *"How much is the Latte?"* or *"Do you have pasta?"*.
- Retrieves the most relevant menu entries from a vector database, then generates the answer from them.
- Replies *"I don't have this item in the menu."* when the answer is not in the data.
- Prints the retrieved documents with every answer, so each response can be traced back to its source.

## How it works

```
menu.json ──► LangChain Documents ──► Embeddings ──► Chroma vector store
                                                          │
User question ──► Retriever (top-10 similarity) ◄─────────┘
                         │
                         ▼
              Prompt (menu context + question) ──► Local LLM ──► Answer + sources
```

1. **Data**: `menu.json` holds 67 items across 13 categories (Appetizers, Pizza, Burgers, Pasta, Drinks, Desserts, etc.), each with a name, description and price.
2. **Two document levels**: every dish becomes an *item* document, and every category becomes a *category* document that lists all its items. This lets the retriever answer both specific questions ("price of Cappuccino") and broad ones ("what drinks do you have").
3. **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` through HuggingFace.
4. **Vector store**: Chroma, persisted to disk, with metadata (`category`, `name`, `price`, `type`).
5. **Retriever**: similarity search returning the top 10 documents.
6. **Generation**: `Qwen2.5-0.5B-Instruct` running locally through a HuggingFace pipeline, wired with LangChain `RetrievalQA` (`stuff` chain) and a strict grounding prompt.

## Tech stack

Python, LangChain, ChromaDB, HuggingFace Transformers, Sentence-Transformers

## Project structure

```
MenuChatBot/
├── MenuData.ipynb      # full pipeline: ingestion, indexing, retrieval, chat loop
├── menu.json           # menu data (67 items, 13 categories)
└── chroma_men_db/      # persisted Chroma vector database
```

## Setup

```bash
pip install langchain langchain-community langchain-chroma langchain-huggingface chromadb sentence-transformers
```

Open `MenuData.ipynb`, run the cells in order, then ask questions in the chat loop. Type `exit` to quit. A GPU is recommended for the local LLM.

## Example

```
Ask about the menu: what drinks do you have

Documents Retrieved:
  1. {'category': 'Drinks', 'name': 'Sprite', 'type': 'item'}
  2. {'category': 'Drinks', 'type': 'category', 'item_count': 8}
  ...
```

## Limitations and next steps

- A 0.5B-parameter model is small. Answer quality improves with a larger model or a hosted API.
- Add automated evaluation (retrieval hit-rate, answer accuracy on a question set).
- Wrap the chatbot in a simple web UI (Streamlit or Gradio).
