# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### 1. Start OpenSearch

Using Docker Compose (easiest):
```bash
docker-compose up -d
```

Or using Docker directly:
```bash
docker run -d \
  -p 9200:9200 \
  -p 9600:9600 \
  -e "discovery.type=single-node" \
  -e "plugins.security.disabled=true" \
  --name opensearch-rag \
  opensearchproject/opensearch:latest
```

Verify it's running:
```bash
curl http://localhost:9200
```

### 2. Setup Python Environment

```bash
# Create virtual environment
python -m venv virtual
source virtual/bin/activate  # Windows: virtual\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure API Key

```bash
# Copy example config
cp .env.example .env

# Edit .env and add your OpenAI API key
echo "OPENAI_API_KEY=sk-your-key-here" > .env
```

### 4. Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

### 5. Upload and Chat

1. Click "Browse files" in the sidebar
2. Upload PDF, DOCX, or other supported documents
3. Click "Process Documents"
4. Start asking questions in the chat!

## Example Questions

- "What are the main topics in these documents?"
- "Summarize the key points"
- "What does it say about [specific topic]?"

## Troubleshooting

**Can't connect to OpenSearch?**
```bash
# Check if OpenSearch is running
docker ps | grep opensearch

# Check OpenSearch health
curl http://localhost:9200/_cluster/health
```

**Missing OpenAI API key?**
- Make sure `.env` file exists
- Check API key is valid
- Restart the Streamlit app

**Document processing fails?**
- Ensure file format is supported (PDF, DOCX, PPTX, TXT, MD)
- Check file isn't corrupted
- Try a smaller file first

## Stop Services

```bash
# Stop Streamlit (Ctrl+C in terminal)

# Stop OpenSearch
docker-compose down

# Or if using docker directly
docker stop opensearch-rag
```

## Next Steps

- Read the full [README.md](README.md) for advanced configuration
- Customize chunking parameters in `.env`
- Try different embedding models
- Adjust the number of retrieved documents (top_k)

## Need Help?

Check the [README.md](README.md) troubleshooting section or open an issue.
