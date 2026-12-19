# Medical RAG System

An end-to-end **Retrieval-Augmented Generation (RAG)** system that answers medical questions using information retrieved from PDF documents.

This project combines semantic search, vector embeddings, a persistent vector database, and Large Language Models (LLMs) to generate context-aware, document-grounded responses.

## Overview

This project implements a complete RAG pipeline that extracts information from medical PDF documents, splits the extracted text into smaller chunks, converts those chunks into vector embeddings, and stores them in a persistent ChromaDB vector database.

When a user submits a question, the system retrieves the three most relevant document chunks using semantic similarity search and passes them as context to a Groq-hosted LLM.

The LLM is instructed to answer using only the retrieved information, provide source references, and indicate when the available documents do not contain sufficient information.

## Architecture

```text
                 Medical PDF
                      |
                      v
                  PDF Loading
                    (PyPDF)
                      |
                      v
               Document Objects
                  (LangChain)
                      |
                      v
                 Text Chunking
        (RecursiveCharacterTextSplitter)
                      |
                      v
                Text Embeddings
             (all-MiniLM-L6-v2)
                      |
                      v
             ChromaDB Vector Store
                      |
                      v
                  User Query
                      |
                      v
                Similarity Search
                 (Top 3 Chunks)
                      |
                      v
               Retrieved Context
                      |
                      v
                   Groq LLM
                (GPT-OSS-20B)
                      |
                      v
               Generated Answer
```

## Technologies Used

| Technology            | Purpose                                         |
| --------------------- | ----------------------------------------------- |
| Python                | Core programming language                       |
| PyPDF                 | Extracting text from PDF documents              |
| LangChain             | Document processing and text splitting          |
| Hugging Face          | Loading and using embedding models              |
| Sentence Transformers | Generating text embeddings                      |
| ChromaDB              | Persistent vector storage and similarity search |
| Groq API              | Large Language Model inference                  |
| OpenAI Python SDK     | Communicating with the Groq API                 |
| python-dotenv         | Managing environment variables                  |
| tiktoken              | Token-based text splitting                      |

## Features

- **PDF Document Loading:** Extracts text from PDF pages using PyPDF.
- **Document Processing:** Converts extracted PDF pages into LangChain Document objects while preserving page metadata.
- **Text Chunking:** Splits documents into smaller chunks with overlapping content.
- **Semantic Embeddings:** Generates normalized vector embeddings using `all-MiniLM-L6-v2`.
- **Persistent Vector Storage:** Stores document embeddings locally using ChromaDB.
- **Semantic Search:** Retrieves the three most relevant document chunks for a user query.
- **Context-Aware Generation:** Supplies retrieved document content to the LLM.
- **Source Information:** Preserves source filenames and page numbers in retrieved document metadata.
- **Grounded Responses:** Instructs the LLM to answer using the provided document context.
- **Interactive CLI:** Allows users to ask multiple questions in a single session.

## Project Structure

```text
rag-system/
│
├── rag.py              # Main RAG implementation
├── symptoms.pdf        # Medical reference PDF
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignored files
└── README.md           # Project documentation
```

**Note:** The `.env` file stores local API credentials, and the `chroma/` directory stores the persistent vector database. Both are excluded from version control through `.gitignore`.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/aditya24-ai/rag-system.git
cd rag-system
```

### 2. Create a Virtual Environment

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
```

Activate the virtual environment.

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory of the project.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from the [Groq Console](https://console.groq.com/).

**Important:** Never commit your `.env` file or expose your API key publicly.

### 5. Add the Medical PDF

Place your medical reference PDF in the project root directory.

The current implementation expects:

```text
symptoms.pdf
```

If your PDF has a different filename, update the filename in `rag.py`.

## Usage

Run the application:

```bash
python rag.py
```

The application will:

1. Load the medical PDF.
2. Extract text from each page.
3. Convert pages into LangChain Document objects.
4. Split documents into smaller chunks.
5. Generate embeddings for the chunks.
6. Store the embeddings in ChromaDB.
7. Wait for user questions.
8. Retrieve the three most relevant chunks.
9. Pass the retrieved context to the LLM.
10. Display the generated response.

### Example Interaction

```text
Ask Something (type "q" to terminate):
What are the symptoms of Type 2 Diabetes?

[Retrieved Context]

[Source 1 | Page 1 | Distance: ...]
...

[Source 2 | Page 2 | Distance: ...]
...

[Source 3 | Page 4 | Distance: ...]
...

[Generated answer based on retrieved context]

Ask Something (type "q" to terminate): q

Good Luck!
```

_The actual retrieved documents, page numbers, distance scores, and generated response depend on the contents of the PDF._

## Implementation Details

### 1. Embedding Model

The project uses the following Hugging Face embedding model:

`sentence-transformers/all-MiniLM-L6-v2`

Embeddings are normalized using:

```python
encode_kwargs={"normalize_embeddings": True}
```

This produces normalized vector representations suitable for cosine-based similarity search.

### 2. Text Chunking

The project uses:

`RecursiveCharacterTextSplitter.from_tiktoken_encoder()`

Configuration:

| Parameter     |      Value |
| ------------- | ---------: |
| Chunk size    | 110 tokens |
| Chunk overlap |  10 tokens |

Chunk overlap helps preserve contextual continuity between consecutive chunks.

### 3. Vector Database

ChromaDB is configured with:

| Configuration         | Value          |
| --------------------- | -------------- |
| Collection name       | `medical_data` |
| Persistence directory | `./chroma`     |
| Distance metric       | Cosine         |

The vector database stores document embeddings and their associated metadata locally.

### 4. Document IDs

MD5 hashing generates deterministic IDs based on document chunk content.

These IDs are passed to ChromaDB when adding documents. Identical chunk content produces identical IDs, even if the chunks originate from different pages or documents. Therefore, this approach may need improvement when handling duplicate content across multiple sources.

### 5. Retrieval

The system uses:

```python
vectorstores.similarity_search_with_score(
    user_input,
    k=3
)
```

This retrieves the three nearest document chunks for a given query.

Chroma returns distance scores rather than similarity percentages. Lower cosine distances generally indicate closer matches.

### 6. LLM Integration

The project communicates with Groq using the OpenAI-compatible Python SDK.

| Configuration | Value                        |
| ------------- | ---------------------------- |
| Provider      | Groq                         |
| Model         | `openai/gpt-oss-20b`         |
| API Interface | OpenAI-compatible Python SDK |

The retrieved document chunks are included in the prompt as context. The model is instructed to avoid using information outside the supplied sources and to provide source references in its response.

## Limitations

- Answer quality depends on the quality and completeness of the source documents.
- Retrieved chunks may not always contain enough information to answer a question.
- Prompt instructions alone cannot guarantee that every generated statement is supported by the documents.
- The current implementation uses a configured PDF file rather than a multi-document management interface.
- If the source PDF changes, outdated chunks may remain in the persistent vector database unless the collection is re-indexed.
- The current MD5-based ID strategy can produce identical IDs for identical chunk content.
- The system has not been validated for clinical use.

## Future Improvements

- Support multiple PDF documents.
- Implement improved document indexing and update handling.
- Introduce similarity-distance thresholds for retrieval.
- Implement conversation history.
- Add a web-based user interface.
- Improve source citation and document traceability.
- Evaluate retrieval quality and answer accuracy.

## Disclaimer

This project is developed for educational purposes to explore Retrieval-Augmented Generation, semantic search, vector databases, and LLM integration.

It is not a medical diagnostic tool and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

## Author

**Aditya Sharma**

GitHub: [@aditya24-ai](https://github.com/aditya24-ai)

**Repository:** [rag-system](https://github.com/aditya24-ai/rag-system)

---

_Built as a hands-on project to explore practical RAG architecture and LLM application development._
