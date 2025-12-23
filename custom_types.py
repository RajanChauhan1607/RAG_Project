import pydantic


class RAGChunkAndSrc(pydantic.BaseModel):
    chunk: list[str]
    source_id: str=None


class RAGSearchResult(pydantic.BaseModel):
    contexts: list[str]
    sources: list[str]

class RagUpsertResult(pydantic.BaseModel):
    ingested: int


class RagQueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int            