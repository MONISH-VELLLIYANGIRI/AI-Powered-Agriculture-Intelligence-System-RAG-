"""Response cleaning utilities for RAG output post-processing."""

import re
from typing import List


def clean_text(text: str) -> str:
    """
    Remove dataset artifacts and format clean text.
    
    Removes patterns like:
    - "instruction:"
    - "input:"
    - "response:"
    - "Answer the following question"
    - Multiple whitespace
    """
    if not text:
        return ""
    
    # Remove instruction/input/response patterns (case-insensitive)
    text = re.sub(r'instruction:\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'input:\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'response:\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'answer:\s*', '', text, flags=re.IGNORECASE)
    
    # Remove "Answer the following question" patterns
    text = re.sub(r'Answer\s+the\s+following\s+question[:\s]*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'question\s*\?', '', text, flags=re.IGNORECASE)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    # Collapse multiple spaces/newlines
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def clean_context_chunks(chunks: List[str], max_length: int = 500) -> str:
    """
    Clean and format retrieved context chunks.
    
    Args:
        chunks: List of raw text chunks from retrieval
        max_length: Maximum characters per chunk to use
    
    Returns:
        Cleaned, concatenated context string
    """
    cleaned = []
    
    for chunk in chunks:
        if not chunk:
            continue
        
        # Split by patterns that separate Q&A structure
        parts = re.split(r'(?:instruction|input):', chunk, flags=re.IGNORECASE)
        relevant_part = parts[-1] if parts else chunk
        
        # Clean the chunk - remove dataset patterns
        clean_chunk = clean_text(relevant_part)
        
        # Remove leading question patterns
        clean_chunk = re.sub(r'^how\s+can\s+i+\s*[^?]*\?\s*', '', clean_chunk, flags=re.IGNORECASE)
        clean_chunk = re.sub(r'^what\s+[^?]*\?\s*', '', clean_chunk, flags=re.IGNORECASE)
        clean_chunk = re.sub(r'^why\s+[^?]*\?\s*', '', clean_chunk, flags=re.IGNORECASE)
        clean_chunk = re.sub(r'^when\s+[^?]*\?\s*', '', clean_chunk, flags=re.IGNORECASE)
        clean_chunk = re.sub(r'^where\s+[^?]*\?\s*', '', clean_chunk, flags=re.IGNORECASE)
        
        # Extract sentences from chunk
        sentences = re.split(r'(?<=[.!?])\s+', clean_chunk)
        good_sentences = []
        
        for sent in sentences:
            sent = sent.strip()
            # Only include complete, substantial sentences
            if len(sent) > 10 and sent[-1] in '.!?':
                good_sentences.append(sent)
        
        # Join good sentences
        if good_sentences:
            chunk_text = " ".join(good_sentences)
            
            # Limit total length at sentence boundaries
            if max_length > 0 and len(chunk_text) > max_length:
                # Take sentences up to max length
                result = ""
                for sent in good_sentences:
                    if len(result) + len(sent) < max_length:
                        result += sent + " "
                    else:
                        break
                chunk_text = result.strip()
            
            if chunk_text:
                cleaned.append(chunk_text)
    
    return "\n\n".join(cleaned)


def remove_repeated_sentences(text: str, similarity_threshold: float = 0.9) -> str:
    """
    Remove or reduce repeated sentences in text.
    
    Args:
        text: Input text
        similarity_threshold: How similar sentences need to be (0-1)
    
    Returns:
        Text with repeated sentences removed/reduced
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    unique_sentences = []
    seen_normalized = set()
    
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        
        # Normalize for comparison (lowercase, remove punctuation)
        normalized = sent.lower()
        normalized = re.sub(r'[,.\'"!?;:]', '', normalized)
        normalized = re.sub(r'\s+', ' ', normalized)
        
        # Check if we've seen this before
        if normalized not in seen_normalized:
            unique_sentences.append(sent)
            seen_normalized.add(normalized)
    
    return " ".join(unique_sentences)


def postprocess_answer(text: str) -> str:
    """
    Post-process the final answer for readability.
    
    - Clean remaining artifacts
    - Extract only complete sentences
    - Remove fragmented/incomplete text
    """
    if not text:
        return (
            "Use practical agriculture basics: keep soil healthy, apply timely irrigation, "
            "and monitor crop condition regularly to improve yield."
        )
    
    # First pass: clean basic artifacts
    text = clean_text(text)
    
    # Remove incomplete/fragmented text patterns
    # Remove pattern: "word w" (looks like incomplete word)
    text = re.sub(r'\s+\w+\s+\w(?:\s|$)', ' ', text)
    
    # Remove repeated "How can I..." or similar question patterns  
    text = re.sub(r'How\s+can\s+I+\s*[^?]*\?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'What\s+[^?]*\?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'Why\s+[^?]*\?\s*', '', text, flags=re.IGNORECASE)
    
    # Remove multiple spaces and clean up
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Extract only complete sentences (those ending with . ! ?)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    complete_sentences = []
    
    for sent in sentences:
        sent = sent.strip()
        # Check if it's a complete sentence
        if sent and len(sent) > 15 and sent[-1] in '.!?':
            # Check for fragmentation (words that are too short or look incomplete)
            words = sent.split()
            # If more than 40% of words are 1-2 chars, it's probably fragmented
            short_words = sum(1 for w in words if len(w) <= 2)
            if short_words / len(words) < 0.4:
                complete_sentences.append(sent)
    
    # If no complete sentences found, try less strict filtering
    if not complete_sentences:
        for sent in sentences:
            sent = sent.strip()
            if sent and len(sent) > 10:
                complete_sentences.append(sent)
    
    if not complete_sentences:
        return (
            "Based on the available agriculture information, focus on balanced nutrients, "
            "appropriate irrigation scheduling, and regular pest and disease monitoring."
        )
    
    # Combine sentences, limiting to first 3-4
    result = " ".join(complete_sentences[:4])
    
    # Remove any remaining question marks or single chars followed by space
    result = re.sub(r'\s+\?\s+', ' ', result)
    result = re.sub(r'(\s\w\s)+', ' ', result)
    
    # Final cleanup
    result = re.sub(r'\s+', ' ', result).strip()
    
    # Ensure proper capitalization and punctuation
    if result and result[0].islower():
        result = result[0].upper() + result[1:]
    
    if result and result[-1] not in '.!?':
        result = result + '.'
    
    # Cap length at 500 chars
    if len(result) > 500:
        result = result[:500].rstrip() + '.'
    
    return result.strip()


def extract_answer_from_context(context: str, question: str) -> str:
    """
    Extract the most relevant part of context as fallback answer.
    
    This is useful when LLM fails and we need a simple extractive answer.
    """
    sentences = re.split(r'(?<=[.!?])\s+', context)
    
    if not sentences:
        return "No relevant information found."
    
    # Take the first 2-3 sentences as extractive answer
    num_sents = min(3, len(sentences))
    extractive = " ".join(sentences[:num_sents])
    
    return clean_text(extractive)
