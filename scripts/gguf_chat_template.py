"""Extrait `tokenizer.chat_template` de l'en-tête d'un GGUF, octet pour octet.

C'est ainsi qu'a été obtenu chase/llm/gemma4_chat_template.jinja : le gabarit que LM
Studio a utilisé pour toutes les campagnes du jalon 2. Seuls les 16 premiers Mo du
fichier sont lus (requête HTTP partielle) : les métadonnées précèdent les poids.

    python -m scripts.gguf_chat_template chase/llm/gemma4_chat_template.jinja
"""

from __future__ import annotations

import argparse
import struct
import urllib.request

GGUF_URL = ("https://huggingface.co/lmstudio-community/gemma-4-12B-it-GGUF/resolve/main/"
            "gemma-4-12B-it-Q6_K.gguf")
HEAD_BYTES = 16 * 2**20
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
            10: "<Q", 11: "<q", 12: "<d"}


def chat_template(head: bytes) -> bytes:
    """Le gabarit, en octets, depuis le début d'un fichier GGUF (format v2 ou v3)."""
    off = 0

    def read(fmt: str):
        nonlocal off
        (value,) = struct.unpack_from(fmt, head, off)
        off += struct.calcsize(fmt)
        return value

    def string() -> bytes:
        nonlocal off
        n = read("<Q")
        off += n
        return head[off - n:off]

    def value(kind: int):
        if kind == 8:
            return string()
        if kind == 9:
            item, n = read("<I"), read("<Q")
            return [value(item) for _ in range(n)]
        return read(_SCALARS[kind])

    if head[:4] != b"GGUF":
        raise ValueError("pas un fichier GGUF")
    off = 4
    read("<I")  # version
    read("<Q")  # nombre de tenseurs
    for _ in range(read("<Q")):
        name, kind = string(), read("<I")
        v = value(kind)
        if name == b"tokenizer.chat_template":
            return v
    raise ValueError("pas de tokenizer.chat_template dans l'en-tête")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--url", default=GGUF_URL)
    args = parser.parse_args()
    import truststore  # comme message.load_tokenizer : TLS intercepté par un antivirus
    truststore.inject_into_ssl()
    request = urllib.request.Request(args.url, headers={"Range": f"bytes=0-{HEAD_BYTES - 1}"})
    with urllib.request.urlopen(request) as response:
        head = response.read()
    with open(args.out, "wb") as f:  # octets exacts : aucune conversion de fin de ligne
        f.write(chat_template(head))


if __name__ == "__main__":
    main()
