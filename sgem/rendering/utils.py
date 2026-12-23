"""Общие вспомогательные функции совмещения и рендера."""

import unicodedata

_INVALID_FILENAME_CHARACTERS = frozenset('<>:"/\\|?*')
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "CONIN$",
    "CONOUT$",
} | {f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "123456789¹²³"}
_MAX_FILENAME_LENGTH = 255


def validate_portable_filename(filename: str) -> None:
    """Проверяет имя файла на общие ограничения Windows, macOS и Linux.

    Отклоняет пути, зарезервированные имена устройств Windows, запрещённые и
    управляющие символы, точки и пробелы в конце имени и некорректный Unicode.
    Ограничивает длину 255 байтами UTF-8 и 255 кодовыми единицами разложенного
    UTF-16. Ограничения полного пути и права доступа зависят от места назначения.
    """
    if not isinstance(filename, str):
        raise TypeError("filename must be a string")
    if not filename or filename in {".", ".."}:
        raise ValueError("filename must be non-empty and cannot be '.' or '..'")
    if any(char in _INVALID_FILENAME_CHARACTERS or ord(char) < 32 for char in filename):
        raise ValueError("filename contains a path separator or a forbidden character")
    if filename.endswith((".", " ")):
        raise ValueError("filename must not end with a dot or space")
    # Имена устройств Windows зарезервированы и с расширением, например CON.x.pdf.
    if filename.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError("filename uses a reserved Windows device name")
    try:
        utf8_length = len(filename.encode("utf-8"))
        # HFS+ хранит имена в разложенной форме. Учитываем и её кодовые единицы UTF-16.
        utf16_length = (
            len(unicodedata.normalize("NFD", filename).encode("utf-16-le")) // 2
        )
    except UnicodeEncodeError as exc:
        raise ValueError("filename must contain valid Unicode characters") from exc
    if max(utf8_length, utf16_length) > _MAX_FILENAME_LENGTH:
        raise ValueError("filename exceeds the portable 255-byte/code-unit limit")
