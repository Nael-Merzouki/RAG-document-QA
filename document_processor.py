import os
from pathlib import Path
from typing import List, Dict
import PyPDF2
#from langchain_text_splitters import RecursiveCharacterTextSplitter

class RecursiveCharacterTextSplitter:
    def __init__(self, chunk_size: int, chunk_overlap: int, separators: List[str]):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators
    
    def split_text(self, text: str) -> List[str]:
        chunks = []
        
        def split_by_separator(text: str, separators: List[str]) -> List[str]:
            if not separators:
                return [text]
            
            separator = separators[0]
            remaining_separators = separators[1:]
            
            if separator:
                splits = text.split(separator)
            else:
                splits = list(text)
            
            final_chunks = []
            for split in splits:
                if len(split) > self.chunk_size:
                    final_chunks.extend(split_by_separator(split, remaining_separators))
                elif split:
                    final_chunks.append(split)
            
            return final_chunks
        
        splits = split_by_separator(text, self.separators)
        
        current_chunk = ""
        for split in splits:
            if len(current_chunk) + len(split) <= self.chunk_size:
                current_chunk += split
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = split
                
                if len(current_chunk) > self.chunk_size:
                    while len(current_chunk) > self.chunk_size:
                        chunks.append(current_chunk[:self.chunk_size])
                        current_chunk = current_chunk[self.chunk_size - self.chunk_overlap:]
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks

class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def process_document(self, file_path: str) -> List[Dict[str, str]]:
        file_extension = Path(file_path).suffix.lower()

        if file_extension == ".pdf":
            text = self._extract_text_file(file_path)
        elif file_extension in [".txt", ".md"]:
            text = self._extract_text_file(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        chunks = self.text_splitter.split_text(text)
    
        document_name = Path(file_path).name
        processed_chunks = []

        for i, chunk in enumerate(chunks):
            processed_chunks.append({
                "text": chunk,
                "source": document_name,
                "chunk_id": i,
                "total_chunks": len(chunks)
            })
        
        return processed_chunks
    
    def _extract_pdf_text(self, file_path: str) -> str:
        text = ""
        try:
            with open(file_path, "rb") as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n--- Page {page_num + 1} ---\n{page_text}"
        except Exception as e:
            raise Exception(f"Error reading PDF: {str(e)}")

        return text
    
    def _extract_text_file(self, file_path: str) -> str:
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()
        except Exception as e:
            raise Exception(f"Error reading text file: {str(e)}")