import re
import typing as tp
URL_PATTERN = re.compile(
    r"""
    \b
    https?://
    [^\s"'<>]+                # Everything until space, quote, or angle bracket
    """,
    re.VERBOSE | re.IGNORECASE
)

def extract_urls(text:str)->tp.Generator[str,None,None]:
    """
    Lazily yields clean URLs from text, stopping at quotes or HTML delimiters.
    """
    for match in URL_PATTERN.finditer(text):
        url = match.group().rstrip('.,)];\'"!?')
        yield url

def url_is_image(url:str)->bool:
    return url.endswith((".png",".jpg",".jpeg",".gif",".bmp",".tiff",".ico",".webp"))