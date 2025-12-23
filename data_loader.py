from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

load_dotenv()

client=OpenAI()
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072    

splitter=SentenceSplitter(chunk_size=1000, chunk_overlap=200) ## represents character counts

def load_and_chunk_pdf(path: str):
    reader=PDFReader()
    docs=reader.load_data(file=path)
    texts=[d.text for d in docs if getattr(d, 'text', None)]
    chunks=[]
    for t in texts:
        split_chunks=splitter.split_text(t)
        chunks.extend(split_chunks)
    return chunks

def embed_texts(texts: list[str]) -> list[list[float]]:
    response=client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )
    return [item.embedding for item in response.data]