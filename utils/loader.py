import os
from io import BytesIO
from pypdf import PdfReader
from docx import Document

def load_document(file_name: str, file_bytes: bytes) -> str:
    """
    Extracts text from a document given its name and content bytes.
    Supports .pdf, .docx, and .txt extensions.
    """
    text = ""
    extension = os.path.splitext(file_name)[1].lower()

    try:
        if extension == ".pdf":
            reader = PdfReader(BytesIO(file_bytes))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        elif extension == ".docx":
            doc = Document(BytesIO(file_bytes))
            for para in doc.paragraphs:
                if para.text.strip():
                    text += para.text + "\n"
        elif extension == ".txt":
            text = file_bytes.decode("utf-8")
        else:
            raise ValueError(f"Unsupported file format: {extension}")
    except Exception as e:
        print(f"Error extracting text from {file_name}: {e}")
        return ""
    
    return text.strip()
