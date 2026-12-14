"""Index service configuration, read once at startup."""
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from retrieval.load import SearchMode
from retrieval.preprocessing import Preprocessing


class IndexSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data_dir: Path = Path("data/raw/rubq")
    index_dir: Path = Path("artifacts/versions")
    read_only: bool = False
    grpc_bind: str | None = None
    mode: SearchMode = "dense"
    top_k: PositiveInt = Field(default=4, le=1000)
    vector_backend: Literal["faiss", "qdrant"] = "faiss"
    qdrant_url: str = "http://localhost:6333"
    model: str = "intfloat/multilingual-e5-base"
    max_length: PositiveInt = 512
    query_prefix: str = "query: "
    document_prefix: str = "passage: "
    device: str | None = None
    batch_size: PositiveInt = 8
    candidate_k: PositiveInt = 100
    rrf_constant: PositiveInt = 60
    min_chars: PositiveInt = 10
    preprocessing: Preprocessing = Preprocessing(True, True)

    @classmethod
    def load(cls):
        return cls.model_validate_json(
            Path(os.getenv("INDEX_CONFIG", "configs/index.json")).read_bytes())


def make_encoder(settings: IndexSettings):
    from sentence_transformers import SentenceTransformer
    from retrieval.config import EncoderConfig
    from retrieval.encoder import Encoder

    model = SentenceTransformer(settings.model, device=settings.device)
    config = EncoderConfig(
        settings.model,
        settings.max_length,
        {"prompt": settings.query_prefix},
        {"prompt": settings.document_prefix},
    )
    return Encoder(model, config, batch_size=settings.batch_size)


def make_store(settings: IndexSettings):
    from retrieval.faiss import FaissStore

    if settings.vector_backend == "qdrant" and settings.mode != "bm25":
        from qdrant_client import QdrantClient
        from retrieval.qdrant import QdrantStore

        return QdrantStore(
            QdrantClient(
                url=settings.qdrant_url,
                api_key=os.getenv("QDRANT_API_KEY"),
                timeout=60,
            )
        )
    return FaissStore()
