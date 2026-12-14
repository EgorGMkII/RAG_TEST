"""Управление сборкой версий индекса и активным Retriever поискового API."""
import logging
from pathlib import Path
from threading import Lock
from uuid import uuid4

from retrieval.load import load_retriever
from retrieval.vector_store import VectorStore
from .build import index_corpus
from .data import inspect_records, load_records
from .settings import IndexSettings, make_encoder, make_store
from .versions import FileVersionRepository, VersionRepository, write_json

logger = logging.getLogger("uvicorn.error")


class IndexService:
    """Хранить активный Retriever и управлять версиями индекса."""

    def __init__(
        self,
        settings: IndexSettings,
        encoder_factory=make_encoder,
        store: VectorStore | None = None,
        *,
        versions: VersionRepository | None = None,
    ):
        """Настроить сервис.

        settings задаёт пути, модели и режим поиска.
        encoder_factory(settings) создаёт энкодер для сборки и поиска.
        store задаёт адаптер хранилища. None выбирает его по settings.
        versions задаёт хранилище статусов и ID активной версии.
        """
        self.settings = settings
        self.root = settings.index_dir
        self.versions = (
            versions
            if versions is not None
            else FileVersionRepository(self.root)
        )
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

        Писатель помечает прерванные сборки как failed. Все процессы
        открывают активную версию, если она опубликована.
        """
        if not self.settings.read_only:
            self.versions.recover_interrupted_builds()
        try:
            self.current()
        except (ValueError, KeyError, OSError):
            logger.exception(
                "Cannot load active version. "
                "Build or activate a compatible index."
            )

    def reserve(self):
        """Зарезервировать одну сборку и вернуть путь нового каталога версии.

        Записывает статус building. При занятой сборке
        выбрасывает BlockingIOError. Блокировку затем освобождает build().
        """
        if not self.build_lock.acquire(blocking=False):
            raise BlockingIOError("Another build is running")
        version = self.root / uuid4().hex
        try:
            self.versions.save_status(
                version.name, {"index_id": version.name, "state": "building"})
        except Exception:
            self.build_lock.release()
            raise
        return version

    def build(self, version: Path, source: Path):
        """Проверить корпус и построить версию индекса в фоновой задаче API.

        version — каталог, полученный от reserve(); source — путь к JSON
        со списком записей uid/text. Отчёт сохраняется в quality.json,
        index_corpus() строит индекс. Статус становится ready или failed.
        Активация готовой версии выполняется отдельным вызовом activate().
        """
        status = {"index_id": version.name}
        try:
            rows, digest = load_records(source)
            report = inspect_records(rows)
            report["min_chars"] = self.settings.min_chars
            report["short_ids"] = [
                str(row["uid"])
                for row in rows
                if len(row["text"].strip()) < self.settings.min_chars
            ]
            write_json(version / "quality.json", report)
            logger.info(
                "Index %s: %d documents, %d short, %d repeated texts, "
                "%d with broken characters",
                version.name, len(rows), len(report["short_ids"]),
                report["identical_text_extra_count"], len(
                    report["broken_character_ids"]),
            )
            if report["duplicate_ids"]:
                raise ValueError(
                    "Duplicate document IDs: "
                    f"{list(report['duplicate_ids'])[:10]}"
                )
            excluded = set(report["short_ids"]) | set(
                report["broken_character_ids"])
            corpus = {str(row["uid"]): row["text"]
                      for row in rows if str(row["uid"]) not in excluded}
            if not corpus:
                raise ValueError("No documents passed quality checks")

            active = self.active
            previous = (
                (self.root / active[0]["index_id"], active[1])
                if active
                else None
            )
            index_corpus(
                corpus,
                self.encoder(),
                version=version,
                store=self.store,
                previous=previous,
                preprocessing=self.settings.preprocessing,
                hybrid=self.settings.mode == "hybrid",
            )
            status.update(
                state="ready", documents=len(corpus), source_sha256=digest
            )
        except Exception as exc:
            logger.exception("Build failed for %s", version.name)
            status.update(state="failed", error=str(exc))
        finally:
            try:
                self.versions.save_status(version.name, status)
            finally:
                self.build_lock.release()

    def status(self, index_id: str) -> dict:
        """Получить состояние сборки версии index_id."""
        return self.versions.get_status(index_id)

    def _load(self, index_id: str):
        """Открыть готовую версию без записи в общий каталог."""
        status = self.status(index_id)
        if status["state"] != "ready":
            raise ValueError("Version is not ready")
        retriever = load_retriever(
            self.root / index_id,
            self.encoder(),
            mode=self.settings.mode,
            candidate_k=self.settings.candidate_k,
            rrf_constant=self.settings.rrf_constant,
            store=self.store,
        )
        return status, retriever

    def current(self):
        """Обновить локальный Retriever при смене опубликованной версии."""
        index_id = self.versions.get_active_id()
        if index_id is None:
            return None
        current = self.active
        if current and current[0]["index_id"] == index_id:
            return current
        with self.activate_lock:
            # Пока ждали блокировку, версия могла смениться или уже
            # загрузиться.
            index_id = self.versions.get_active_id()
            if index_id is None:
                return None
            if self.active is None or self.active[0]["index_id"] != index_id:
                self.active = self._load(index_id)
                logger.info("Loaded index %s (%s)",
                            index_id, self.settings.mode)
            return self.active

    def activate(self, index_id: str):
        """Опубликовать версию для всех реплик после успешной загрузки."""
        with self.activate_lock:
            current = self._load(index_id)
            self.versions.set_active_id(index_id)
            self.active = current
            logger.info("Activated %s (%s)", index_id, self.settings.mode)
