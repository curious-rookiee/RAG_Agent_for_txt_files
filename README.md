# Project Management Q\&A Agent 🤖

This project is a, interactive RAG (Retrieval-Augmented Generation) agent designed to answer questions about your project management documents. It runs entirely on your local machine using Ollama and provides the source file for each answer.

## ✨ Features

  * **Answers from Your Docs**: Responds to questions based on the content of local `.txt` files.
  * **Source Attribution**: Cites the specific file used to generate an answer.

-----

## ⚙️ How It Works

The agent uses a RAG pipeline to provide answers:

1.  **Load**: Ingests all `.txt` files from the `project_data` folder.
2.  **Chunk**: Splits the documents into smaller, manageable pieces.
3.  **Embed**: Converts each piece into a numerical vector representing its meaning using `nomic-embed-text`.
4.  **Store**: Indexes these vectors in a `Chroma` vector database.
5.  **Retrieve & Generate**: When you ask a question, the agent finds the most relevant chunks of text, adds them to a prompt, and uses the `gemma:4b` model to generate a fact-based answer.

-----

## 🚀 Getting Started

### Prerequisites

  * Python 3.8+
  * [Ollama](https://ollama.com/) installed and running.

### How to Use

1.  **Add Your Data:**
    Create a folder named `project_data` and place your project-related `.txt` files inside it.


3.  **Ask Questions:**
    Once the agent initializes, you will see a `You:` prompt. Type your question and press Enter.

    ```
    You: What are the main risks for the Phoenix project?

    Agent: The main risk is the intermittent downtime of the third-party payment gateway API.
    Source: project_data\risk_log.txt
    ```

4.  **Exit the Agent:**
    To stop the agent, type `quit` or `exit` and press Enter.