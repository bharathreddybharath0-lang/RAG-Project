from typing import List, Dict, Any

def chunk_text(text: str, source: str, chunk_size: int = 600, overlap: int = 100) -> List[Dict[str, Any]]:
    """
    Splits text into smaller chunks of specified size with an overlap.
    Preserves basic semantic meaning by splitting at spaces if possible.
    """
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size

        if end >= text_length:
            chunk = text[start:]
            chunks.append({"text": chunk.strip(), "metadata": {"source": source}})
            break

        # Try to find a space to split on to avoid breaking words
        split_index = text.rfind(" ", start, end)
        if split_index == -1 or split_index <= start:
            # If no space found, just cut at chunk_size
            split_index = end

        chunk = text[start:split_index]
        chunks.append({"text": chunk.strip(), "metadata": {"source": source}})
        
        start = split_index - overlap
        
        # Ensure we always move forward
        if start <= 0 or split_index <= start:
            start += overlap + 1

    return chunks
