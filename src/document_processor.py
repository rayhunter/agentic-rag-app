"""Document processing with Docling."""
from pathlib import Path
from typing import List, Dict
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Process documents using Docling."""

    def __init__(self):
        """Initialize the document processor."""
        # Configure PDF pipeline options (with OCR and table structure disabled for better compatibility)
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = False

        # Create format options
        pdf_format_option = PdfFormatOption(pipeline_options=pipeline_options)

        self.converter = DocumentConverter(
            allowed_formats=[
                InputFormat.PDF,
                InputFormat.DOCX,
                InputFormat.PPTX,
                InputFormat.HTML,
                InputFormat.IMAGE,
                InputFormat.ASCIIDOC,
                InputFormat.MD,
            ],
            format_options={
                InputFormat.PDF: pdf_format_option,
            },
        )

        # Fallback converter with minimal processing for problematic PDFs
        fallback_options = PdfPipelineOptions()
        fallback_options.do_ocr = False
        fallback_options.do_table_structure = False
        fallback_pdf_option = PdfFormatOption(pipeline_options=fallback_options)

        self.fallback_converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF],
            format_options={InputFormat.PDF: fallback_pdf_option},
        )
    
    def process_document(self, file_path: str) -> Dict[str, any]:
        """
        Process a single document and extract content.

        Args:
            file_path: Path to the document file

        Returns:
            Dictionary containing document metadata and content
        """
        try:
            logger.info(f"Processing document: {file_path}")

            # Try primary converter
            try:
                result = self.converter.convert(file_path)
                text_content = result.document.export_to_markdown()
            except Exception as e:
                logger.warning(f"Primary conversion failed, trying fallback: {str(e)}")

                # Try fallback for PDFs using PyPDF
                if file_path.lower().endswith('.pdf'):
                    from pypdf import PdfReader

                    reader = PdfReader(file_path)
                    text_content = ""
                    for page_num, page in enumerate(reader.pages, 1):
                        text_content += f"\n\n## Page {page_num}\n\n"
                        text_content += page.extract_text()

                    logger.info(f"Successfully extracted text using PyPDF fallback")
                else:
                    raise  # Re-raise for non-PDF files

            # Extract metadata
            metadata = {
                "file_name": Path(file_path).name,
                "file_path": file_path,
                "num_pages": len(text_content.split("## Page")) - 1 if "## Page" in text_content else 1,
                "format": Path(file_path).suffix[1:].upper(),
            }

            return {
                "content": text_content,
                "metadata": metadata,
                "success": True,
            }

        except Exception as e:
            logger.error(f"Error processing document {file_path}: {str(e)}")
            return {
                "content": "",
                "metadata": {"file_name": Path(file_path).name, "error": str(e)},
                "success": False,
            }
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            chunk_size: Size of each chunk in characters
            overlap: Overlap between chunks in characters
            
        Returns:
            List of text chunks
        """
        if not text:
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundary
            if end < text_length:
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > chunk_size * 0.5:  # Only break if we're past halfway
                    chunk = chunk[:break_point + 1]
                    end = start + break_point + 1
            
            chunks.append(chunk.strip())
            start = end - overlap
        
        return [c for c in chunks if c]  # Filter empty chunks
    
    def process_and_chunk(
        self, 
        file_path: str, 
        chunk_size: int = 500, 
        overlap: int = 50
    ) -> List[Dict[str, any]]:
        """
        Process document and return chunked content with metadata.
        
        Args:
            file_path: Path to document
            chunk_size: Size of each chunk
            overlap: Overlap between chunks
            
        Returns:
            List of dictionaries containing chunks and metadata
        """
        result = self.process_document(file_path)
        
        if not result["success"]:
            return []
        
        chunks = self.chunk_text(result["content"], chunk_size, overlap)
        
        return [
            {
                "text": chunk,
                "metadata": {
                    **result["metadata"],
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                }
            }
            for idx, chunk in enumerate(chunks)
        ]
