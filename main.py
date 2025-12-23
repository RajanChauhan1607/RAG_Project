import logging
from fastapi import FastAPI
import inngest
import inngest.fast_api
from inngest.experimental import ai
from dotenv import load_dotenv
import uuid
import os
import datetime
from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import RAGChunkAndSrc, RagUpsertResult, RagQueryResult, RAGSearchResult

load_dotenv()

inngest_client=inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer()
)

@inngest_client.create_function(
    fn_id="Rag: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/inngest_pdf") ## Event to trigger on to run function
)
async def rag_ingest_pdf(ctx: inngest.Context) : ## function definition
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path=ctx.event.data["pdf_path"]
        source_id= ctx.event.data.get("source_id", pdf_path)
        chunks=load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunk=chunks, source_id=source_id)

    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RagUpsertResult:
        chunks=chunks_and_src.chunk
        source_id=chunks_and_src.source_id
        vecs=embed_texts(chunks)
        ids= [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
        payloads=[{"text": chunks[i], "source": source_id} for i in range(len(chunks))]
        qdrant=QdrantStorage()
        qdrant.upsert(ids, vecs, payloads)
        return RagUpsertResult(ingested=len(chunks))


    chunks_and_src= await ctx.step.run("load and chunk PDF", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("embed and upsert", lambda: _upsert(chunks_and_src), output_type=RagUpsertResult)
    return ingested.model_dump()


@inngest_client.create_function(
    fn_id="Rag: Query",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai") ## Event to trigger on to run function
)
async def rag_query_pdf_ai(ctx: inngest.Context) : ## function definition
    def _search(question: str,top_k: int=5) -> RAGSearchResult:
        query_vec=embed_texts([question])[0]
        store=QdrantStorage()
        found=store.search(query_vec, top_k=top_k)
        return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])
        
    question=ctx.event.data["question"]
    top_k=int(ctx.event.data.get("top_k",5))

    found= await ctx.step.run("search vector DB", lambda: _search(question, top_k), output_type=RAGSearchResult)

    context_block="\n\n".join(f"-{c}" for c in found.contexts)
    user_content=(
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n"
        "Answer concisely based on the context provided."
    )

    adapter=ai.openai.Adapter(
        auth_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4o-mini",
    )

    res=await ctx.step.ai.infer(
        "generate answer with AI",
        adapter=adapter,
        body={
            "max_tokens": 1024,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant that provides answers based on provided context."},
                {"role": "user", "content": user_content}
                
                
            ]
        }
    )

    answer= res["choices"][0]["message"]["content"].strip()
    return {"answer": answer, "sources": found.sources, "num_contexts": len(found.contexts)}

app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf,rag_query_pdf_ai],serve_path="/api/inngest")