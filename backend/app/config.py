"""
Application configuration via pydantic-settings.
All config is loaded from environment variables with sensible defaults.
"""
import os
import secrets
from functools import lru_cache
from typing import Literal

from pydantic import ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ── App ──────────────────────────────────────────────
    APP_NAME: str = "ATLAS"
    SECRET_KEY: str = ""
    DEBUG: bool = False
    ENVIRONMENT: str = "development"
    ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:7860"

    # ── Database ─────────────────────────────────────────
    DATABASE_URL: str = "sqlite:///./data/app.db"
    DATABASE_POOL_SIZE: int = 10
    DATABASE_MAX_OVERFLOW: int = 25
    DATABASE_POOL_PRE_PING: bool = True
    CORPUS_STORE_BACKEND: str = "auto"

    # ── Auth ─────────────────────────────────────────────
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_EXPIRY_MINUTES: int = 15
    JWT_REFRESH_EXPIRY_DAYS: int = 7
    GOOGLE_CLIENT_ID: str = ""
    GOOGLE_CLIENT_SECRET: str = ""
    GOOGLE_DRIVE_REDIRECT_URI: str = "http://localhost:8000/api/v1/auth/google-drive/callback"
    HF_CLIENT_ID: str = ""
    HF_CLIENT_SECRET: str = ""
    HF_REDIRECT_URI: str = ""
    FRONTEND_URL: str = "http://localhost:3000"
    EMAIL_VERIFICATION_TOKEN_EXPIRE_HOURS: int = 24

    # ── Email verification ───────────────────────────────
    MAIL_USERNAME: str = ""
    MAIL_PASSWORD: str = ""
    MAIL_FROM: str = ""
    MAIL_SERVER: str = ""
    MAIL_PORT: int = 587
    MAIL_STARTTLS: bool = True
    MAIL_SSL_TLS: bool = False

    # Google Drive background sync
    DRIVE_SYNC_ENABLED: bool = False
    DRIVE_SYNC_INTERVAL_MINUTES: int = 60
    GOOGLE_SERVICE_ACCOUNT_FILE: str = ""

    # Celery / Redis background processing
    CELERY_ENABLED: bool = False
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"
    CELERY_TASK_TRACK_STARTED: bool = True
    REDIS_URL: str = ""
    CACHE_TTL: int = 3600
    CACHE_LRU_MAX_SIZE: int = 128

    # ── Document Processing ──────────────────────────────
    DOC_PROCESSING_TIMEOUT_MINUTES: int = 30
    DOC_PROCESSING_MAX_RETRIES: int = 3
    DOC_PROCESSING_RETRY_DELAY_SECONDS: int = 30
    DOC_CLEANUP_MAX_AGE_DAYS: int = 90

    # ── File Upload ──────────────────────────────────────
    UPLOAD_DIR: str = "./data/uploads"
    MAX_UPLOAD_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: set = {
        "pdf",
        "docx",
        "txt",
        "md",
        "py",
        "js",
        "ts",
        "tsx",
        "java",
        "cpp",
        "c",
        "cs",
        "go",
        "rs",
        "sql",
        "ipynb",
    }
    ALLOWED_MIME_TYPES: dict = {
        ".pdf": ["application/pdf"],
        ".docx": [
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/zip",
        ],
        ".txt": ["text/plain"],
        ".md": ["text/markdown"],
        ".py": ["text/x-python", "application/x-python-code", "text/plain"],
        ".js": ["application/javascript", "text/javascript", "text/plain"],
        ".ts": ["application/typescript", "text/typescript", "text/plain"],
        ".tsx": ["application/typescript", "text/typescript", "text/plain"],
        ".java": ["text/x-java-source", "text/x-java", "text/plain"],
        ".cpp": ["text/x-c++src", "text/x-c++hdr", "text/plain"],
        ".c": ["text/x-csrc", "text/x-chdr", "text/plain"],
        ".cs": ["text/x-csharp", "text/x-csharp", "text/plain"],
        ".go": ["text/x-go", "text/x-go-source", "text/plain"],
        ".rs": ["text/x-rust", "text/x-rust-source", "text/plain"],
        ".sql": ["text/x-sql", "application/sql", "text/plain"],
        ".ipynb": ["application/json", "text/plain"],
    }

    # ── RAG Pipeline ─────────────────────────────────────
    CHUNK_SIZE: int = 420
    CHUNK_OVERLAP: int = 80
    PARENT_CHUNK_SIZE: int = 1600
    PARENT_CHUNK_OVERLAP: int = 160
    PDF_USE_DOCLING: bool = True
    PDF_EXTRACTION_MODE: str = "auto"
    PDF_USE_UNSTRUCTURED: bool = False
    TOP_K_RETRIEVAL: int = 36 # Fetch a broad candidate pool across documents
    TOP_K_RERANK: int = 16 # Final number of chunks to return after reranking

    # ── Knowledge Graph (GraphRAG) ───────────────────────
    GRAPH_PERSIST_DIR: str = "./data/graphs"
    GRAPH_ENTITY_LABELS: set = {
        "PERSON",
        "ORG",
        "GPE",
        "LOC",
        "PRODUCT",
        "EVENT",
        "WORK_OF_ART",
        "LAW",
        "NORP",
        "FAC",
    }
    GRAPH_MAX_RELATIONSHIPS: int = 12

    # ── Embeddings ─────────────────────────────────────────
    # This experimental branch targets Ubuntu bare metal on a Xeon/Tesla T4 host.
    # Other machines can still opt into local, local_balanced, wsl_t4, lan_client,
    # or custom. Use lan_client when ATLAS runs on a GPU-less box and reaches
    # Ollama over the LAN instead of on localhost.
    MODEL_PROFILE: str = "wsl_t4"
    DEVICE: str = "cpu"
    EMBEDDING_DEVICE: str = "cpu"
    RERANKER_DEVICE: str = "cpu"
    EMBEDDING_MODEL: str = "intfloat/multilingual-e5-small"
    EMBEDDING_DIMENSION: int = 384
    EMBEDDING_INDEX_VERSION: str = "hierarchical-e5-v2"
    EMBEDDING_BATCH_SIZE: int = 32
    CPU_THREADS: int = 0  # 0 lets PyTorch choose from the available Xeon cores.
    # "local" runs EMBEDDING_MODEL in-process via sentence-transformers (needs a
    # capable CPU/GPU on this machine). "ollama" delegates embedding calls to a
    # remote Ollama server instead — useful when this host is too weak/old for
    # local inference (e.g. no AVX2) but a beefier box on the LAN already runs
    # Ollama for the chat LLM. EMBEDDING_MODEL still picks the model family (it
    # drives the E5/Qwen3 query-passage prefixing below); EMBEDDING_OLLAMA_MODEL
    # is the actual tag requested from Ollama, which uses its own naming scheme.
    EMBEDDING_BACKEND: str = "local"
    EMBEDDING_OLLAMA_MODEL: str = "qwen3-embedding:0.6b"

    # ── ChromaDB ─────────────────────────────────────────
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"

    # ── LLM (HuggingFace Inference API) ──────────────────
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")  # HuggingFace API token (set in .env)
    LLM_MODEL: str = "qwen3:4b-instruct-2507-q4_K_M"
    LLM_CONTEXT_WINDOW: int = 8192
    LLM_MAX_NEW_TOKENS: int = 4096
    LLM_TEMPERATURE: float = 0.3
    LLM_REQUEST_TIMEOUT_SECONDS: int = 900
    LLM_DISABLE_THINKING: bool = False
    OLLAMA_BASE_URL: str = ""
    OLLAMA_KEEP_ALIVE: str = "5m"
    AGENT_PLANNER_MAX_TOKENS: int = 768
    AGENT_SYNTHESIS_MAX_TOKENS: int = 2048
    AGENT_MAX_ITERATIONS: int = 4  # Three research steps plus one mandatory final synthesis
    RESEARCH_MAX_ROUNDS: int = 2
    RESEARCH_TIMEOUT_SECONDS: int = 1800
    RESEARCH_SYNTHESIS_RESERVE_SECONDS: int = 600
    RESEARCH_MAX_FACETS: int = 6
    RESEARCH_MIN_EVIDENCE_PER_FACET: int = 1
    RESEARCH_PIPELINE_VERSION: str = "evidence-agent-v2"
    SUMMARY_MAX_TOKENS: int = 512

    # ── LangSmith Tracing (optional) ─────────────────────
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGSMITH_PROJECT: str = "pdf-assistant-rag"

    # ── Reranker ─────────────────────────────────────────
    RERANKER_MODEL: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    RERANK_MAX_LENGTH: int = 2048
    RERANK_BATCH_SIZE: int = 32
    # Weights dtype for a local reranker: float32 (default), float16, bfloat16
    # or auto (float16 on CUDA). fp16 uses the T4's tensor cores (~8x FP32).
    RERANKER_DTYPE: str = "float32"
    # local = sentence-transformers in this process; http = a /rerank endpoint
    # (llama.cpp server --reranking, TEI or Infinity), e.g. on the GPU server
    # when the ATLAS client has no GPU.
    RERANKER_BACKEND: Literal["local", "http"] = "local"
    RERANKER_URL: str = "http://localhost:8081/v1/rerank"
    RERANKER_HTTP_MODEL: str = ""
    RERANKER_HTTP_TIMEOUT_SECONDS: int = 60
    # Scale of the remote scores: probability (llama-server, Jina-style APIs;
    # converted back to logits) or logit (TEI with raw_scores).
    RERANKER_HTTP_SCORES: Literal["probability", "logit"] = "probability"
    RERANK_RELEVANCE_THRESHOLD: float = 0.5
    RERANK_SCORE_MARGIN: float = 0.15
    RETRIEVAL_PLANNER_MAX_TOKENS: int = 256
    RETRIEVAL_PLANNER_TIMEOUT_SECONDS: int = 30
    RETRIEVAL_PLANNER_VERSION: str = "facets-json-mode-v2"
    NLI_MODEL: str = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
    NLI_ENTAILMENT_THRESHOLD: float = 0.65
    NLI_VERIFIER_VERSION: str = "multilingual-nli-v1"
    # Numeric check of the evidence review. False = paper behaviour: a lexical
    # token that reads "2016 con" as "2016con" and flags correct claims, forcing
    # a rewrite. True = compare normalised values (app/rag/numbers.py).
    EVIDENCE_NUMBER_NORMALIZATION: bool = False
    # Synthesis attempts on simple_rag / scoped_rag before pruning (paper: 2).
    # 1 skips the rewrite and goes straight to pruning.
    DIRECT_RAG_MAX_ATTEMPTS: int = Field(default=2, ge=1, le=2)
    # Text the evidence review checks a cited claim against. False = paper
    # behaviour: the child chunk, although the model wrote from the wider parent
    # passage (context_text), so values visible to the model read as missing.
    # True = the same passage the model saw.
    EVIDENCE_CHECK_PARENT_TEXT: bool = False
    # Sentence splitting for the evidence review and pruning. False = paper
    # behaviour: split after every ". ", which breaks "Ae. albopictus" or a
    # quoted passage and leaves fragments such as "albopictus* ...". True = keep
    # abbreviations, lowercase continuations and open quotes inside the sentence.
    EVIDENCE_ROBUST_SENTENCE_SPLIT: bool = False
    # True: research draft, claim audit and repair start with the same evidence
    # block, so Ollama/llama.cpp reuse its KV cache instead of re-reading ~2-3k
    # prompt tokens per call (large on CPU/Metal prefill). Off by default so the
    # paper's prompt layout stays the default.
    RESEARCH_SHARED_EVIDENCE_PREFIX: bool = False
    # Coverage audit of research_rag that names no relevant excerpt. False =
    # paper behaviour: keep none, so the draft gets no evidence and the answer
    # ends in an abstention (a strict judge such as qwen3:14b does this whenever
    # it finds no facet covered). True = keep all retrieved evidence, as the
    # audit's error fallback already does; verify and repair still prune what
    # the evidence does not support.
    RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY: bool = False
    # Finer version of the above: when the audit names no excerpt and covers no
    # facet, keep only the N most central excerpts (highest summed relevance
    # across facets) instead of none or all. 0 = off. Takes precedence over
    # RESEARCH_AUDIT_KEEP_EVIDENCE_ON_EMPTY.
    RESEARCH_AUDIT_KEEP_TOP_ON_EMPTY: int = Field(default=0, ge=0, le=24)
    # ── Vision / Image captioning ─────────────────────
    VISION_PROVIDER: str | None = None  # e.g. 'openai'
    VISION_MODEL: str | None = None
    OPENAI_API_KEY: str = ""

    # ── Workspace Invitation ─────────────────────────
    APP_URL: str = "http://localhost:3000"
    INVITE_TOKEN_EXPIRY_HOURS: int = 72
    EMAIL_FROM: str = "no-reply@example.com"
    SMTP_HOST: str = ""
    SMTP_PORT: int = 0
    SMTP_USER: str = ""
    SMTP_PASSWORD: str = ""

    #--- Code Help --------------------------------
    CODE_REVIEW_LLM_MODEL: str = "qwen3-coder"
    CODE_REVIEW_TEMPERATURE: float = 0
    CODE_REVIEW_MAX_CHARS: int = 12000

    @model_validator(mode="after")
    def validate_runtime(self):
        environment = str(self.ENVIRONMENT).lower()
        profile = str(self.MODEL_PROFILE).lower()
        extraction_mode = str(self.PDF_EXTRACTION_MODE).lower()

        # PDF_USE_DOCLING remains a compatibility switch for existing installs.
        # New configurations should use PDF_EXTRACTION_MODE directly.
        if "PDF_EXTRACTION_MODE" not in self.model_fields_set and "PDF_USE_DOCLING" in self.model_fields_set:
            extraction_mode = "quality" if self.PDF_USE_DOCLING else "fast"
            self.PDF_EXTRACTION_MODE = extraction_mode

        if profile == "research_gpu":
            # Keep large, parallel embedding batches on the host CPU/RAM and
            # reserve NVIDIA memory for reranking and Ollama. Explicit env
            # overrides remain available for CPU-only deployments.
            if "DEVICE" not in self.model_fields_set:
                self.DEVICE = "cuda"
            if "EMBEDDING_DEVICE" not in self.model_fields_set:
                self.EMBEDDING_DEVICE = "cpu"
            if "RERANKER_DEVICE" not in self.model_fields_set:
                self.RERANKER_DEVICE = "cuda"
            if "EMBEDDING_BATCH_SIZE" not in self.model_fields_set:
                self.EMBEDDING_BATCH_SIZE = 64
            if "EMBEDDING_MODEL" not in self.model_fields_set:
                self.EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
            if "EMBEDDING_DIMENSION" not in self.model_fields_set:
                self.EMBEDDING_DIMENSION = 1024
            if "EMBEDDING_INDEX_VERSION" not in self.model_fields_set:
                self.EMBEDDING_INDEX_VERSION = "hierarchical-qwen3-1024-v1"
            if "RERANKER_MODEL" not in self.model_fields_set:
                self.RERANKER_MODEL = "Qwen/Qwen3-Reranker-0.6B"
            if "LLM_MODEL" not in self.model_fields_set:
                self.LLM_MODEL = "qwen3:30b-a3b"
            if "LLM_CONTEXT_WINDOW" not in self.model_fields_set:
                self.LLM_CONTEXT_WINDOW = 32768
            self.RETRIEVAL_PLANNER_VERSION = "research-brief-qwen3-v1"
        elif profile == "local_balanced":
            if "DEVICE" not in self.model_fields_set:
                self.DEVICE = "mps"
            if "EMBEDDING_DEVICE" not in self.model_fields_set:
                self.EMBEDDING_DEVICE = "mps"
            if "RERANKER_DEVICE" not in self.model_fields_set:
                self.RERANKER_DEVICE = "cpu"
            if "EMBEDDING_BATCH_SIZE" not in self.model_fields_set:
                self.EMBEDDING_BATCH_SIZE = 4
            if "CPU_THREADS" not in self.model_fields_set:
                self.CPU_THREADS = 4
            if "EMBEDDING_MODEL" not in self.model_fields_set:
                self.EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
            if "EMBEDDING_DIMENSION" not in self.model_fields_set:
                self.EMBEDDING_DIMENSION = 1024
            if "EMBEDDING_INDEX_VERSION" not in self.model_fields_set:
                self.EMBEDDING_INDEX_VERSION = "hierarchical-qwen3-1024-v1"
        elif profile in {"wsl_t4", "ubuntu_t4"}:
            # Keep the 16 GB T4 dedicated to Ollama. Retrieval models use the
            # high-core-count Xeon in both WSL and native Ubuntu deployments.
            profile_defaults = {
                "DEVICE": "cpu",
                "EMBEDDING_DEVICE": "cpu",
                "RERANKER_DEVICE": "cpu",
                "EMBEDDING_BATCH_SIZE": 64,
                "CPU_THREADS": 28,
                "EMBEDDING_MODEL": "Qwen/Qwen3-Embedding-0.6B",
                "EMBEDDING_DIMENSION": 1024,
                "EMBEDDING_INDEX_VERSION": "hierarchical-qwen3-1024-v1",
                "RERANKER_MODEL": "Qwen/Qwen3-Reranker-0.6B",
                "RERANK_MAX_LENGTH": 1024,
                "LLM_MODEL": "qwen3:14b-q4_K_M",
                "LLM_CONTEXT_WINDOW": 8192,
                "LLM_MAX_NEW_TOKENS": 3072,
                "LLM_REQUEST_TIMEOUT_SECONDS": 900,
                "LLM_DISABLE_THINKING": True,
                "OLLAMA_KEEP_ALIVE": "30m",
                "AGENT_PLANNER_MAX_TOKENS": 384,
                "AGENT_SYNTHESIS_MAX_TOKENS": 2048,
                "RESEARCH_MAX_ROUNDS": 2,
                "RESEARCH_TIMEOUT_SECONDS": 1800,
                "RESEARCH_SYNTHESIS_RESERVE_SECONDS": 600,
                "RESEARCH_MAX_FACETS": 5,
                "TOP_K_RETRIEVAL": 30,
                "TOP_K_RERANK": 12,
                "PDF_EXTRACTION_MODE": "auto",
            }
            if profile == "ubuntu_t4":
                profile_defaults["OLLAMA_BASE_URL"] = "http://127.0.0.1:11434"
            for field_name, value in profile_defaults.items():
                if field_name not in self.model_fields_set:
                    setattr(self, field_name, value)
            extraction_mode = str(self.PDF_EXTRACTION_MODE).lower()
            self.RETRIEVAL_PLANNER_VERSION = "research-brief-qwen3-v1"
        elif profile == "lan_client":
            # ATLAS runs on a machine with no GPU — and possibly old enough to
            # lack AVX2 — while Ollama serves the LLM from another host on the
            # LAN (e.g. a Windows box with a Tesla T4, reached over Ethernet).
            # Everything that can be offloaded goes to that host; what has to
            # stay local (reranker, NLI verifier, PDF extraction) is kept small
            # on purpose. OLLAMA_BASE_URL is required — see the check below.
            profile_defaults = {
                "DEVICE": "cpu",
                "EMBEDDING_DEVICE": "cpu",
                "RERANKER_DEVICE": "cpu",
                "EMBEDDING_BACKEND": "ollama",
                "EMBEDDING_OLLAMA_MODEL": "qwen3-embedding:0.6b",
                "EMBEDDING_MODEL": "Qwen/Qwen3-Embedding-0.6B",
                "EMBEDDING_DIMENSION": 1024,
                "EMBEDDING_INDEX_VERSION": "hierarchical-qwen3-1024-v1",
                "EMBEDDING_BATCH_SIZE": 8,
                # 0 lets PyTorch size itself to whatever this machine has; the
                # Xeon-sized default of the T4 profiles would oversubscribe it.
                "CPU_THREADS": 0,
                "LLM_MODEL": "qwen3:14b-q4_K_M",
                "LLM_CONTEXT_WINDOW": 8192,
                "LLM_MAX_NEW_TOKENS": 3072,
                "LLM_REQUEST_TIMEOUT_SECONDS": 900,
                "LLM_DISABLE_THINKING": True,
                "OLLAMA_KEEP_ALIVE": "30m",
                # The reranker stays on the base multilingual MiniLM instead of
                # Qwen3-Reranker-0.6B: it is the heaviest stage left on this CPU.
                "RERANK_MAX_LENGTH": 1024,
                "AGENT_PLANNER_MAX_TOKENS": 384,
                "AGENT_SYNTHESIS_MAX_TOKENS": 2048,
                "RESEARCH_MAX_ROUNDS": 2,
                "RESEARCH_TIMEOUT_SECONDS": 1800,
                "RESEARCH_SYNTHESIS_RESERVE_SECONDS": 600,
                "RESEARCH_MAX_FACETS": 5,
                "TOP_K_RETRIEVAL": 30,
                "TOP_K_RERANK": 12,
                # Docling's quality path runs layout models through torch, which
                # is the slowest ingestion stage by far on this class of CPU.
                "PDF_EXTRACTION_MODE": "fast",
            }
            for field_name, value in profile_defaults.items():
                if field_name not in self.model_fields_set:
                    setattr(self, field_name, value)
            extraction_mode = str(self.PDF_EXTRACTION_MODE).lower()
            self.RETRIEVAL_PLANNER_VERSION = "research-brief-qwen3-v1"
        elif profile not in {"local", "custom"}:
            raise ValueError(
                "MODEL_PROFILE must be local, local_balanced, custom, research_gpu, "
                "wsl_t4, ubuntu_t4, or lan_client"
            )

        if extraction_mode not in {"auto", "fast", "quality"}:
            raise ValueError("PDF_EXTRACTION_MODE must be auto, fast, or quality")

        if self.CORPUS_STORE_BACKEND == "auto":
            self.CORPUS_STORE_BACKEND = (
                "postgres" if self.DATABASE_URL.startswith("postgresql") else "local"
            )
        if self.CORPUS_STORE_BACKEND not in {"local", "postgres"}:
            raise ValueError("CORPUS_STORE_BACKEND must be local, postgres, or auto")
        if self.CORPUS_STORE_BACKEND == "postgres" and not self.DATABASE_URL.startswith("postgresql"):
            raise ValueError("The postgres corpus backend requires a PostgreSQL DATABASE_URL")
        if self.RESEARCH_MAX_ROUNDS < 1 or self.RESEARCH_MAX_ROUNDS > 4:
            raise ValueError("RESEARCH_MAX_ROUNDS must be between 1 and 4")
        if self.EMBEDDING_BATCH_SIZE < 1:
            raise ValueError("EMBEDDING_BATCH_SIZE must be positive")
        if self.CPU_THREADS < 0:
            raise ValueError("CPU_THREADS cannot be negative")
        self.EMBEDDING_BACKEND = str(self.EMBEDDING_BACKEND).strip().lower()
        if self.EMBEDDING_BACKEND not in {"local", "ollama"}:
            raise ValueError("EMBEDDING_BACKEND must be local or ollama")
        if self.EMBEDDING_BACKEND == "ollama" and not self.EMBEDDING_OLLAMA_MODEL.strip():
            raise ValueError("EMBEDDING_OLLAMA_MODEL cannot be empty when EMBEDDING_BACKEND=ollama")
        self.OLLAMA_BASE_URL = self.OLLAMA_BASE_URL.strip().rstrip("/")
        if self.OLLAMA_BASE_URL and not self.OLLAMA_BASE_URL.startswith(
            ("http://", "https://")
        ):
            raise ValueError("OLLAMA_BASE_URL must use http:// or https://")
        if profile == "lan_client" and not self.OLLAMA_BASE_URL:
            raise ValueError(
                "MODEL_PROFILE=lan_client serves the LLM from another machine, so "
                "OLLAMA_BASE_URL must name it explicitly (e.g. http://192.168.1.10:11434). "
                "Nothing is derived from the default route: that would point at the router."
            )
        if not self.OLLAMA_KEEP_ALIVE.strip():
            raise ValueError("OLLAMA_KEEP_ALIVE cannot be empty")
        if self.RESEARCH_TIMEOUT_SECONDS < 30 or self.RESEARCH_TIMEOUT_SECONDS > 7200:
            raise ValueError("RESEARCH_TIMEOUT_SECONDS must be between 30 and 7200")
        if self.LLM_REQUEST_TIMEOUT_SECONDS < 10 or self.LLM_REQUEST_TIMEOUT_SECONDS > 3600:
            raise ValueError("LLM_REQUEST_TIMEOUT_SECONDS must be between 10 and 3600")
        if not 10 <= self.RESEARCH_SYNTHESIS_RESERVE_SECONDS < self.RESEARCH_TIMEOUT_SECONDS:
            raise ValueError(
                "RESEARCH_SYNTHESIS_RESERVE_SECONDS must be at least 10 and below RESEARCH_TIMEOUT_SECONDS"
            )

        if not self.SECRET_KEY:
            if environment == "production":
                raise ValueError("SECRET_KEY must be set when ENVIRONMENT=production")
            self.SECRET_KEY = secrets.token_urlsafe(32)
        return self

    @property
    def cors_origins(self) -> list[str]:
        if self.ENVIRONMENT == "production":
            return [o.strip() for o in self.ALLOWED_ORIGINS.split(",")]
        return ["*"]


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance — loaded once on startup."""
    return Settings()
