"""Normalization shared by document indexing and query encoding."""
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Preprocessing:
    unicode_nfc: bool = False
    collapse_spaces: bool = False

    def apply(self, text: str) -> str:
        if self.unicode_nfc:
            text = unicodedata.normalize("NFC", text)
        return " ".join(text.split()) if self.collapse_spaces else text
