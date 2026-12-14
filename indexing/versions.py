"""Хранение статусов версий и указателя на активный индекс."""
import json
from pathlib import Path
from typing import Protocol

from retrieval.files import atomic_write


def write_json(path: Path, data: dict) -> None:
    """Атомарно записать словарь data в JSON-файл path."""
    atomic_write(path, json.dumps(data, ensure_ascii=False).encode("utf-8"))


class VersionRepository(Protocol):
    """Хранилище статусов сборки и ID активной версии."""

    def recover_interrupted_builds(self) -> None: ...

    def get_status(self, index_id: str) -> dict: ...

    def save_status(self, index_id: str, status: dict) -> None: ...

    def get_active_id(self) -> str | None: ...

    def set_active_id(self, index_id: str) -> None: ...


class FileVersionRepository:
    """Метаданные в общем каталоге версий, доступном писателю и репликам."""

    def __init__(self, root: Path):
        self.root = root

    def recover_interrupted_builds(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for path in self.root.glob("*/status.json"):
            index_id = path.parent.name
            status = self.get_status(index_id)
            if status["state"] == "building":
                self.save_status(
                    index_id,
                    {
                        **status,
                        "state": "failed",
                        "error": "Build interrupted",
                    },
                )

    def get_status(self, index_id: str) -> dict:
        return json.loads((self.root / index_id / "status.json").read_bytes())

    def save_status(self, index_id: str, status: dict) -> None:
        write_json(self.root / index_id / "status.json", status)

    def get_active_id(self) -> str | None:
        try:
            return json.loads(
                (self.root / "active.json").read_bytes())["index_id"]
        except FileNotFoundError:
            return None

    def set_active_id(self, index_id: str) -> None:
        write_json(self.root / "active.json", {"index_id": index_id})
