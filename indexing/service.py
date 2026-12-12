"""Управление сборкой версий индекса и активным Retriever поискового API."""
import json
import logging
from pathlib import Path
from threading import Lock
from uuid import uuid4

from retrieval.files import atomic_write
from retrieval.load import load_retriever
from retrieval.vector_store import VectorStore
from .build import index_corpus
from .data import inspect_records, load_records, validate_data_quality
from .settings import IndexSettings, make_encoder, make_store

logger = logging.getLogger("uvicorn.error")


def write_json(path: Path, data: dict) -> None:
    """Атомарно записать словарь data в JSON-файл path."""
    atomic_write(path, json.dumps(data, ensure_ascii=False).encode("utf-8"))


class IndexService:
    """Хранит активный Retriever и координирует сборку и переключение версий."""

    def __init__(self, settings: IndexSettings, encoder_factory=make_encoder,
                 store: VectorStore | None = None):
        """Настроить сервис.

        settings задаёт пути, модели и режим поиска.
        encoder_factory(settings) создаёт энкодер для сборки или загрузки версии.
        store задаёт адаптер векторного хранилища; None выбирает его по settings.
        """
        self.settings = settings
        self.root = settings.index_dir
        self.encoder_factory = encoder_factory
        self.store = store if store is not None else make_store(settings)
        self.active = None
        self.build_lock = Lock()
        self.activate_lock = Lock()

    def encoder(self):
        """Создать энкодер по настройкам; для режима BM25 вернуть None."""
        if self.settings.mode != "bm25":
            encoder = self.encoder_factory(self.settings)
            logger.info("Loaded encoder %s", self.settings.model)
            return encoder

    def start(self):
        """Подготовить каталог версий и восстановить активный Retriever.

        Прерванные сборки помечаются failed. ID загружаемой версии читается
        из settings.index_dir/active.json. При отсутствии файла сервис ждёт
        сборки и активации версии через API.
        """
        if not self.settings.read_only:
            self.root.mkdir(parents=True, exist_ok=True)
            for file in self.root.glob("*/status.json"):
                status = json.loads(file.read_bytes())
                if status["state"] == "building":
                    write_json(file, {**status, "state": "failed", "error": "Build interrupted"})
        try:
            self.current()
        except (ValueError, KeyError, OSError):
            logger.exception("Cannot load active version. Build or activate a compatible index.")

    def reserve(self):
        """Зарезервировать одну сборку и вернуть путь нового каталога версии.

        Создаёт status.json со статусом building. При занятой сборке
        выбрасывает BlockingIOError. Блокировку затем освобождает build().
        """
        if not self.build_lock.acquire(blocking=False):
            raise BlockingIOError("Another build is running")
        version = self.root / uuid4().hex
        try:
            write_json(version / "status.json", {"index_id": version.name, "state": "building"})
        except Exception:
            self.build_lock.release()
            raise
        return version

    def build(self, version: Path, source: Path):
        """Проверить корпус и построить версию индекса в фоновой задаче API.

        version — каталог, полученный от reserve(); source — путь к JSON
        со списком записей uid/text. Отчёт сохраняется в quality.json,
        построение выполняет index_corpus(). Статус становится ready или failed.
        Активация готовой версии выполняется отдельным вызовом activate().
        """
        status = {"index_id": version.name}
        try:
            rows, digest = load_records(source)
            report = inspect_records(rows)
            report["min_chars"] = self.settings.min_chars
            report["short_ids"] = [str(row["uid"]) for row in rows
                                   if len(row["text"].strip()) < self.settings.min_chars]
            write_json(version / "quality.json", report)
            logger.info("Index %s: %d documents, %d short, %d repeated texts",
                        version.name, len(rows), len(report["short_ids"]), report["identical_text_extra_count"])
            validate_data_quality({"corpus": report})
            corpus = {str(row["uid"]): row["text"] for row in rows}
            index_corpus(corpus, self.encoder(), version=version, store=self.store,
                         preprocessing=self.settings.preprocessing, hybrid=self.settings.mode == "hybrid")
            status.update(state="ready", documents=len(corpus), source_sha256=digest)
        except Exception as exc:
            logger.exception("Build failed for %s", version.name)
            status.update(state="failed", error=str(exc))
        finally:
            try:
                write_json(version / "status.json", status)
            finally:
                self.build_lock.release()

    def status(self, index_id: str):
        """Прочитать status.json версии с именем каталога index_id."""
        return json.loads((self.root / index_id / "status.json").read_bytes())

    def _load(self, index_id: str):
        """Открыть готовую версию без записи в общий каталог."""
        status = self.status(index_id)
        if status["state"] != "ready":
            raise ValueError("Version is not ready")
        retriever = load_retriever(
            self.root / index_id, self.encoder(), mode=self.settings.mode,
            candidate_k=self.settings.candidate_k, rrf_constant=self.settings.rrf_constant,
            store=self.store,
        )
        return status, retriever

    def current(self):
        """Обновить локальный Retriever при смене опубликованной версии."""
        pointer = self.root / "active.json"
        try:
            index_id = json.loads(pointer.read_bytes())["index_id"]
        except FileNotFoundError:
            return None
        current = self.active
        if current and current[0]["index_id"] == index_id:
            return current
        with self.activate_lock:
            # Пока ждали блокировку, версия могла смениться или уже загрузиться.
            index_id = json.loads(pointer.read_bytes())["index_id"]
            if self.active is None or self.active[0]["index_id"] != index_id:
                self.active = self._load(index_id)
                logger.info("Loaded index %s (%s)", index_id, self.settings.mode)
            return self.active

    def activate(self, index_id: str):
        """Опубликовать версию для всех реплик после успешной загрузки."""
        with self.activate_lock:
            current = self._load(index_id)
            write_json(self.root / "active.json", {"index_id": index_id})
            self.active = current
            logger.info("Activated %s (%s)", index_id, self.settings.mode)
