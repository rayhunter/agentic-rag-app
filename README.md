# 🤖 Agentic RAG Application

An intelligent Retrieval-Augmented Generation (RAG) system built with Streamlit, Docling, OpenSearch, and PydanticAI.

## Features

- **📄 Multi-format Document Processing**: Process PDF, DOCX, PPTX, HTML, Markdown, and images using Docling
- **🔍 Vector Search**: Fast semantic search with OpenSearch and sentence transformers
- **🤖 Agentic AI**: Intelligent question answering using PydanticAI with tool calling
- **💬 Chat Interface**: User-friendly Streamlit interface with chat history
- **📊 Analytics**: View document statistics and index information

## Architecture

```
├── app.py                  # Main Streamlit application
├── src/
│   ├── config.py          # Configuration management
│   ├── document_processor.py  # Docling-based document processing
│   ├── vector_store.py    # OpenSearch vector store
│   └── rag_agent.py       # PydanticAI agent implementation
├── data/                  # Uploaded documents storage
└── docs/                  # Documentation
```

## Prerequisites

1. **Python 3.9+**
2. **OpenSearch** (running locally or remotely)
3. **OpenAI API Key**

### Install OpenSearch

**Using Docker:**
```bash
docker run -d \
  -p 9200:9200 \
  -p 9600:9600 \
  -e "discovery.type=single-node" \
  -e "plugins.security.disabled=true" \
  opensearchproject/opensearch:latest
```

**Or download from:** https://opensearch.org/downloads.html

## Installation

1. **Clone or navigate to the project:**
```bash
cd agentic-rag-app
```

2. **Create virtual environment:**
```bash
python -m venv virtual
source virtual/bin/activate  # On Windows: virtual\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Configure environment:**
```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:
```env
OPENAI_API_KEY=sk-your-key-here
```

## Usage

1. **Start OpenSearch** (if using Docker):
```bash
docker start <opensearch-container-id>
```

2. **Run the application:**
```bash
streamlit run app.py
```

3. **Access the UI:**
   - Open browser to `http://localhost:8501`
   - Upload documents in the sidebar
   - Click "Process Documents"
   - Start asking questions!

## Configuration

Edit `.env` file to customize:

```env
# OpenAI
OPENAI_API_KEY=your_key_here

# OpenSearch
OPENSEARCH_HOST=localhost
OPENSEARCH_PORT=9200
OPENSEARCH_USER=admin
OPENSEARCH_PASSWORD=admin

# Application
INDEX_NAME=rag_documents
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

## How It Works

1. **Document Processing (Docling)**:
   - Extracts text from various document formats
   - Performs OCR on images and PDFs
   - Extracts tables and structures
   - Converts to markdown format

2. **Chunking**:
   - Splits documents into overlapping chunks
   - Preserves context with configurable overlap
   - Maintains metadata for each chunk

3. **Vector Storage (OpenSearch)**:
   - Generates embeddings using sentence transformers
   - Stores in OpenSearch with KNN index
   - Enables fast semantic search

4. **Agentic RAG (PydanticAI)**:
   - Agent uses tools to search knowledge base
   - Synthesizes information from multiple sources
   - Provides confidence levels and citations
   - Structured output with Pydantic models

## Example Queries

- "What are the main topics covered in the documents?"
- "Summarize the key findings from the research papers"
- "What does the document say about [specific topic]?"
- "Compare the approaches mentioned in different documents"

## API Usage

You can also use the components programmatically:

```python
from src.config import Config
from src.document_processor import DocumentProcessor
from src.vector_store import OpenSearchVectorStore
from src.rag_agent import RAGAgent

# Initialize components
processor = DocumentProcessor()
vector_store = OpenSearchVectorStore(...)
agent = RAGAgent(vector_store, Config.OPENAI_API_KEY)

# Process document
chunks = processor.process_and_chunk("document.pdf")
vector_store.add_documents(chunks)

# Query
response = agent.query_sync("What is this document about?")
print(response.answer)
```

## Troubleshooting

**OpenSearch connection error:**
- Ensure OpenSearch is running: `curl http://localhost:9200`
- Check credentials in `.env`

**Document processing fails:**
- Ensure Docling dependencies are installed
- Check file format is supported

**Out of memory:**
- Reduce `CHUNK_SIZE` in `.env`
- Use smaller embedding model

## Technologies

- **[Streamlit](https://streamlit.io/)**: Web interface
- **[Docling](https://github.com/DS4SD/docling)**: Document processing
- **[OpenSearch](https://opensearch.org/)**: Vector database
- **[PydanticAI](https://ai.pydantic.dev/)**: Agentic framework
- **[Sentence Transformers](https://www.sbert.net/)**: Embeddings

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a PR.
