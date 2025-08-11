
import typing as tp
from pydantic import BaseModel, Field
from typing_extensions import TypedDict, List, NotRequired, Required, Literal
from utils import extract_urls

class CSEThumbnail(TypedDict):
    src: Required[str]
    width: NotRequired[str]
    height: NotRequired[str]

class CSEImage(TypedDict):
    src: Required[str]

class Xfn(TypedDict, total=False):
    pass

class PageMap(TypedDict, total=False):
    cse_thumbnail: NotRequired[List[CSEThumbnail]]
    xfn: NotRequired[List[Xfn]]
    metatags: NotRequired[List[dict[str, str]]]
    cse_image: NotRequired[List[CSEImage]]

class SearchResult(BaseModel):
    kind: Literal["customsearch#result"]
    title: str
    snippet: str
    htmlSnippet: str
    formattedUrl: str
    htmlFormattedUrl: str
    pagemap: tp.Optional[PageMap] = Field(default=None)

    def extract_urls(self)->tp.Generator[str,None,None]:
        for url in extract_urls(self.model_dump_json(exclude={"kind"},exclude_none=True)):
            yield url


class Result(BaseModel):
    def __str__(self)->str:
        return self.model_dump_json(exclude_none=True)

    def __repr__(self)->str:
        return self.model_dump_json(exclude_none=True)

    data: tp.Union[str,SearchResult]
    links: list[str]
    images: tp.Optional[list[str]] = Field(default=None)
