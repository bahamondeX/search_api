import os
import asyncio
import json
import time
import re
import spacy
import typing as tp
import httpx
from playwright.async_api import async_playwright, Browser, BrowserContext, Playwright
from quipubase import Quipubase
from bs4 import BeautifulSoup
from loguru import logger
from typing import AsyncGenerator, Set, Optional, Deque, Tuple, List, Dict, Any
from urllib.parse import urljoin, urlparse, unquote, quote_plus
from collections import deque
import hashlib
import asyncio.subprocess
from functools import lru_cache
from typedefs import Result
from utils import url_is_image

# Load spaCy model once at module level for performance
try:
	nlp = spacy.load("en_core_web_sm")
except Exception:
	nlp = None

# Compiled regex patterns for better performance
URL_RE = re.compile(
	r"""(?xi)
	\b
	https?://
	(?:[^\s"'<>\\\)\]]+)
	""",
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SENTENCE_SPLIT_RE = re.compile(r'[.!?]+\s+')
_WHITESPACE_RE = re.compile(r'\s+')

# Social media patterns for URL detection
SOCIAL_PATTERNS = {
	"linkedin": re.compile(r'https?://(?:www\.)?linkedin\.com/(?:in|company|pub)/[^/\s]+', re.I),
	"facebook": re.compile(r'https?://(?:www\.)?facebook\.com/[^/\s]+', re.I),
	"twitter": re.compile(r'https?://(?:www\.)?(?:twitter|x)\.com/[^/\s]+', re.I),
	"instagram": re.compile(r'https?://(?:www\.)?instagram\.com/[^/\s]+', re.I),
	"youtube": re.compile(r'https?://(?:www\.)?youtube\.com/(?:c/|channel/|user/|@)[^/\s]+', re.I),
	"tiktok": re.compile(r'https?://(?:www\.)?tiktok\.com/@[^/\s]+', re.I),
	"reddit": re.compile(r'https?://(?:www\.)?reddit\.com/(?:r/|u/|user/)[^/\s]+', re.I),
	"github": re.compile(r'https?://(?:www\.)?github\.com/[^/\s]+', re.I),
}

# Precompiled sets for faster lookups
SKIP_SUBSTRINGS = frozenset([
	"/cdn-cgi/", ".css", ".js", ".ico", ".pdf", ".mp4", ".mp3", ".zip",
	"javascript:", "mailto:", "tel:", "#", "static.licdn.com", "facebook.com/tr",
	"doubleclick.net", "googletagmanager.com", "google-analytics.com", "fonts.googleapis.com",
])

SOCIAL_DOMAINS = frozenset([
	"linkedin.com", "facebook.com", "twitter.com", "x.com", "instagram.com",
	"tiktok.com", "youtube.com", "reddit.com", "github.com"
])

BOILERPLATE_PATTERNS = frozenset([
	"privacy policy", "terms of service", "cookie policy", "terms and conditions",
	"user agreement", "community guidelines", "help center", "contact us", "careers",
	"press", "support", "sign up", "sign in", "log in", "log out", "register",
	"follow us", "like us", "share", "tweet", "post", "comment", "notification",
	"settings", "preferences", "account", "profile", "home", "news feed", "timeline",
	"messages", "we use cookies", "accept cookies", "this website uses",
	"all rights reserved", "copyright", "powered by", "loading...",
])

UI_WORDS = frozenset([
	"home", "menu", "search", "login", "signup", "profile", "settings",
	"notifications", "messages", "share", "like", "follow", "post"
])

NOISY_TAGS = frozenset(["script", "style", "nav", "footer", "header", "aside", "noscript", "iframe"])
SOCIAL_NOISY_TAGS = frozenset(["script", "style", "noscript"])

@lru_cache(maxsize=10000)
def _cached_url_check(url_lower: str) -> bool:
	"""Cached URL validation for performance."""
	return any(s in url_lower for s in SKIP_SUBSTRINGS)

@lru_cache(maxsize=1000)
def _cached_social_check(url_lower: str) -> bool:
	"""Cached social domain check."""
	return any(domain in url_lower for domain in SOCIAL_DOMAINS)

@lru_cache(maxsize=10000)
def _cached_boilerplate_check(text_lower: str) -> bool:
	"""Cached boilerplate pattern check."""
	return any(p in text_lower for p in BOILERPLATE_PATTERNS)

def extract_urls_from_text(text: str) -> list[str]:
	"""Optimized URL extraction with deduplication."""
	if not text:
		return []
	
	matches = []
	seen = set()
	
	for m in URL_RE.finditer(text):
		url = m.group(0)
		url = url.rstrip('.,;:)"\'\]\}!?').lstrip('("\'[{')
		url = _HTML_TAG_RE.sub("", url)
		url = unquote(url)
		if url and url not in seen:
			seen.add(url)
			matches.append(url)
	return matches

def extract_social_links_from_text(text: str) -> Dict[str, List[str]]:
	"""Extract social media links from text using regex patterns."""
	social_links = {}
	
	for platform, pattern in SOCIAL_PATTERNS.items():
		matches = pattern.findall(text)
		if matches:
			social_links[platform] = list(set(matches))  # Deduplicate
	
	return social_links


class Service(Quipubase):
	def __init__(self, max_concurrent: int = 15, upsert_batch_size: int = 32):
		super().__init__()
		self._playwright: Optional[Playwright] = None
		self._browser: Optional[Browser] = None
		self._context: Optional[BrowserContext] = None
		self._processed_urls: Set[str] = set()
		self._failed_urls: Set[str] = set()
		self._content_hashes: Set[str] = set()
		self._semaphore = asyncio.Semaphore(max_concurrent)
		self._upsert_batch_size = upsert_batch_size
		self._upsert_buffer: List[Result] = []

		# Optimized configuration
		self.max_url_length = 2000
		self.search_page_size = 10
		self.max_links_per_result = 50
		self.sentences_per_paragraph = 4
		self.continuous_pages = 50  # Fetch 50 pages continuously
		
		# Connection pooling
		self._http_client: Optional[httpx.AsyncClient] = None

	async def _get_http_client(self) -> httpx.AsyncClient:
		"""Reuse HTTP client for better connection pooling."""
		if not self._http_client:
			connector = httpx.AsyncHTTPTransport(
				limits=httpx.Limits(max_connections=50, max_keepalive_connections=30),
				retries=2
			)
			self._http_client = httpx.AsyncClient(
				timeout=httpx.Timeout(25.0, connect=8.0),
				transport=connector,
				http2=True
			)
		return self._http_client

	def _hash_content(self, text: str) -> str:
		"""Optimized content hashing."""
		normalized = _WHITESPACE_RE.sub(' ', text.lower().strip())
		return hashlib.sha256(normalized.encode('utf-8')).hexdigest()

	async def _get_context(self) -> BrowserContext:
		"""Optimized browser context with better performance settings."""
		if not self._playwright:
			self._playwright = await async_playwright().start()
		if not self._browser:
			self._browser = await self._playwright.chromium.launch(
				headless=True,
				args=[
					"--no-sandbox",
					"--disable-dev-shm-usage",
					"--disable-blink-features=AutomationControlled",
					"--disable-extensions",
					"--no-first-run",
					"--disable-default-apps",
					"--disable-gpu",
					"--disable-web-security",
					"--disable-background-timer-throttling",
					"--disable-backgrounding-occluded-windows",
					"--disable-renderer-backgrounding",
					"--disable-features=TranslateUI",
					"--disable-ipc-flooding-protection",
					"--memory-pressure-off",
				],
			)
		if not self._context:
			self._context = await self._browser.new_context(
				user_agent=(
					"Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
					"AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
				),
				viewport={"width": 1280, "height": 720},
				locale="en-US",
				ignore_https_errors=True,
				java_script_enabled=True,  # Enable JS for social content
			)
		return self._context

	async def _close_browser(self):
		"""Enhanced cleanup."""
		try:
			if self._http_client:
				await self._http_client.aclose()
				self._http_client = None
			if self._context:
				await self._context.close()
				self._context = None
			if self._browser:
				await self._browser.close()
				self._browser = None
			if self._playwright:
				await self._playwright.stop()
				self._playwright = None
		except Exception as e:
			logger.debug(f"Error closing browser/playwright: {e}")

	@lru_cache(maxsize=5000)
	def _normalize_url_cached(self, base_url: str, href: str) -> Optional[str]:
		"""Cached URL normalization for repeated patterns."""
		try:
			if not href or len(href) > self.max_url_length:
				return None
			href = href.strip()
			
			if href.startswith(("javascript:", "mailto:", "tel:", "#")):
				return None
			if href.startswith("//"):
				return f"https:{href}"
			if href.startswith(("http://", "https://")):
				return href.split('"')[0].split("'")[0]
			if href.startswith("/"):
				parsed = urlparse(base_url)
				return f"{parsed.scheme}://{parsed.netloc}{href}"
			return urljoin(base_url, href)
		except Exception:
			return None

	def _should_skip_url(self, url: str) -> bool:
		"""Optimized URL filtering with caching."""
		if not url or len(url) > self.max_url_length or url in self._failed_urls:
			return True
		return _cached_url_check(url.lower())

	def _is_social_network(self, url: str) -> bool:
		"""Cached social network detection."""
		return _cached_social_check(url.lower())

	def _is_boilerplate_text(self, text: str) -> bool:
		"""Optimized boilerplate detection."""
		if not text or len(text) < 50:
			return True
		
		text_lower = text.lower()
		if _cached_boilerplate_check(text_lower):
			return True
		
		words = text.split()
		if len(set(words)) < 5:
			return True
		
		# Quick UI word ratio check
		ui_count = sum(1 for w in words if w.lower() in UI_WORDS)
		return len(words) > 0 and ui_count / len(words) > 0.3

	def chunk_into_paragraphs(self, text: str) -> List[str]:
		"""Optimized text chunking."""
		if not text or not text.strip():
			return []
		
		text = text.strip()
		paragraphs = []
		
		if nlp:
			# Use spaCy with sentence boundary detection disabled for speed
			doc = nlp(text, disable=["tagger", "parser", "ner"])
			sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
		else:
			sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
		
		# Vectorized paragraph creation
		for i in range(0, len(sentences), self.sentences_per_paragraph):
			paragraph_sentences = sentences[i:i + self.sentences_per_paragraph]
			if len(paragraph_sentences) >= 2:
				paragraph = ' '.join(paragraph_sentences)
				if len(paragraph) > 100:
					paragraphs.append(paragraph)
		
		return paragraphs

	async def _scrape_page_for_social_links(self, url: str) -> Dict[str, List[str]]:
		"""Scrape a page specifically for social media links using BS4."""
		try:
			client = await self._get_http_client()
			resp = await client.get(url, follow_redirects=True)
			resp.raise_for_status()
			
			soup = BeautifulSoup(resp.text, "lxml")
			
			# Remove script and style tags
			for tag in soup(["script", "style"]):
				tag.decompose()
			
			# Extract all text and links
			page_text = soup.get_text()
			social_links = extract_social_links_from_text(page_text)
			
			# Also check href attributes for social links
			for a in soup.find_all("a", href=True):
				href = a.get("href")
				if href:
					normalized_url = self._normalize_url_cached(url, href)
					if normalized_url:
						for platform, pattern in SOCIAL_PATTERNS.items():
							if pattern.match(normalized_url):
								if platform not in social_links:
									social_links[platform] = []
								if normalized_url not in social_links[platform]:
									social_links[platform].append(normalized_url)
			
			return social_links
			
		except Exception as e:
			logger.debug(f"Failed to scrape social links from {url}: {e}")
			return {}

	async def _scrape_url(self, url: str) -> Optional[Tuple[Result, List[Result]]]:
		"""Performance-optimized URL scraping with social link extraction."""
		if url in self._processed_urls or self._should_skip_url(url):
			return None
		
		is_social = self._is_social_network(url)
		
		async with self._semaphore:
			context = await self._get_context()
			page = await context.new_page()
			
			try:
				# Optimized resource blocking for non-social sites
				if not is_social:
					block_patterns = [
						"**/*.woff*", "**/*.mp4", "**/*.mp3", "**/*.zip",
						"**/*.ico", "**/*.png", "**/*.jpg", "**/*.jpeg", "**/*.gif"
					]
					await asyncio.gather(*[
						page.route(pattern, lambda route: route.abort())
						for pattern in block_patterns
					], return_exceptions=True)

				timeout = 20000 if is_social else 10000
				await page.goto(url, wait_until="domcontentloaded", timeout=timeout)
				
				# Wait for dynamic content
				await page.wait_for_timeout(1200 if is_social else 400)

				content = await page.content()
				soup = BeautifulSoup(content, "lxml")

				# Remove noisy tags
				tags_to_remove = SOCIAL_NOISY_TAGS if is_social else NOISY_TAGS
				for tag in soup(list(tags_to_remove)):
					tag.decompose()

				# Extract main content
				main_selectors = (
					["main", '[data-test-id="main-feed"]', '[role="main"]']
					if is_social else ["main", "article", '[role="main"]', ".content"]
				)

				main_content = None
				for sel in main_selectors:
					main_content = soup.select_one(sel)
					if main_content:
						break
				
				if not main_content:
					main_content = soup.body

				text = main_content.get_text(" ", strip=True) if main_content else ""
				text = _WHITESPACE_RE.sub(' ', text)

				# Extract social links and add to regular links
				page_social_links = extract_social_links_from_text(content)
				all_social_urls = []
				for platform_links in page_social_links.values():
					all_social_urls.extend(platform_links)
				
				# Also check for social links in href attributes
				for a in soup.find_all("a", href=True, limit=200):
					href = a.get("href")
					if href:
						normalized_url = self._normalize_url_cached(url, href)
						if normalized_url:
							for platform, pattern in SOCIAL_PATTERNS.items():
								if pattern.match(normalized_url):
									all_social_urls.append(normalized_url)

				# Extract regular links and images
				links_task = asyncio.create_task(self._extract_links(soup, url))
				images_task = asyncio.create_task(self._extract_images(soup, url))
				
				links_set, images_set = await asyncio.gather(links_task, images_task)
				
				# Combine regular links with social links
				all_links = list(links_set) + list(set(all_social_urls))  # Deduplicate social URLs
				
				self._processed_urls.add(url)

				min_len = 120 if is_social else 100
				if text and len(text) > min_len and not self._is_boilerplate_text(text):
					paragraphs = self.chunk_into_paragraphs(text)
					if paragraphs:
						# Optimized deduplication
						unique_paragraphs = []
						for paragraph in paragraphs:
							content_hash = self._hash_content(paragraph)
							if content_hash not in self._content_hashes:
								self._content_hashes.add(content_hash)
								unique_paragraphs.append(paragraph)
						
						if unique_paragraphs:
							page_links = all_links[:self.max_links_per_result]  # Include social links
							page_images = list(images_set)[:self.max_links_per_result]
							
							main_result = Result(
								data=unique_paragraphs[0], 
								links=page_links, 
								images=page_images
							)
							
							additional_chunks = [
								Result(
									data=paragraph, 
									links=page_links, 
									images=page_images
								)
								for paragraph in unique_paragraphs[1:]
							]
							
							return main_result, additional_chunks
				return None
				
			except Exception as e:
				logger.debug(f"Scrape failed {url}: {e}")
				self._failed_urls.add(url)
				return None
			finally:
				await page.close()

	async def _extract_links(self, soup: BeautifulSoup, base_url: str) -> set[str]:
		"""Optimized link extraction."""
		links_set = set()
		for a in soup.find_all("a", href=True, limit=150):
			href = a.get("href")
			if href:
				n = self._normalize_url_cached(base_url, href)
				if n and not self._should_skip_url(n) and n not in self._processed_urls:
					if not url_is_image(n):
						links_set.add(n)
		return links_set

	async def _extract_images(self, soup: BeautifulSoup, base_url: str) -> set[str]:
		"""Optimized image extraction."""
		images_set = set()
		for img in soup.find_all("img", src=True, limit=50):
			src = img.get("src")
			if src:
				n = self._normalize_url_cached(base_url, src)
				if n and not self._should_skip_url(n):
					images_set.add(n)
		return images_set

	def _should_upsert(self, result: Result) -> bool:
		"""Optimized upsert decision."""
		try:
			text_content = getattr(result, "data", None)
			links = getattr(result, "links", None) or []
			images = getattr(result, "images", None) or []
			
			return (
				text_content and
				not self._is_boilerplate_text(text_content) and
				(links or images)
			)
		except Exception:
			return False

	async def _upsert_batch(self, namespace: str):
		"""Immediate batch upsert when buffer is full."""
		if not self._upsert_buffer:
			return
		
		try:
			texts, metadata = [], []
			for r in self._upsert_buffer:
				serialized = self._serialize_result(r)
				if serialized:
					texts.append(serialized.get("text", "")[:10000])
					metadata.append({k: v for k, v in serialized.items() if k != "text"})
			
			if texts:
				await self.vector.upsert(
					namespace=namespace,
					input=texts,
					model="gemini-embedding-001",
					metadata=metadata,
				)
				logger.debug(f"Upserted batch of {len(texts)} items")
		except Exception as e:
			logger.error(f"Batch upsert failed: {e}")
		finally:
			self._upsert_buffer.clear()

	async def _add_to_upsert_buffer(self, result: Result, namespace: str):
		"""Add result to buffer and upsert when batch size reached."""
		if self._should_upsert(result):
			self._upsert_buffer.append(result)
			if len(self._upsert_buffer) >= self._upsert_batch_size:
				await self._upsert_batch(namespace)

	def _serialize_result(self, r: Result) -> Optional[Dict[str, Any]]:
		"""Optimized result serialization."""
		try:
			if hasattr(r, "model_dump"):
				d = r.model_dump(exclude_none=True)
			elif hasattr(r, "dict"):
				d = r.model_dump(exclude_none=True)
			elif hasattr(r, "__dict__"):
				d = vars(r)
			elif isinstance(r, dict):
				d = r
			else:
				return None
			
			result_dict = {}
			if "data" in d:
				result_dict["data"] = d["data"]
			if "links" in d:
				result_dict["links"] = d["links"]
			if "images" in d:
				result_dict["images"] = d["images"]
			
			return result_dict
		except Exception as e:
			logger.debug(f"Serialize result error: {e}")
		return None

	def _print_result(self, result: Result):
		"""Optimized JSON printing."""
		try:
			payload = self._serialize_result(result) or {}
			try:
				import orjson
				print(orjson.dumps(payload).decode(), flush=True)
			except ImportError:
				print(json.dumps(payload, default=str, ensure_ascii=False, separators=(',', ':')), flush=True)
		except Exception as e:
			logger.error(f"JSON print error: {e}")

	async def run(self, namespace: str, query: str, limit:int) -> AsyncGenerator[Result, None]:
		"""Continuous search and scraping with social link extraction."""
		api_key = os.getenv('SEARCH_ENGINE_API_KEY')
		cse_id = os.getenv('SEARCH_ENGINE_ID')
		
		if not api_key or not cse_id:
			logger.error("Missing SEARCH_ENGINE_API_KEY or SEARCH_ENGINE_ID environment variables")
			return
		
		if not query.strip():
			logger.error("Empty query provided")
			return
		
		logger.info(f"Starting continuous search for query: '{query}' - will fetch {self.continuous_pages} pages")
		
		client = await self._get_http_client()
		start_index = 1
		url_queue = deque()
		pages_fetched = 0
		
		try:
			while pages_fetched < limit:
				encoded_query = quote_plus(query.strip())
				
				params = {
					'key': api_key,
					'cx': cse_id,
					'q': encoded_query,
					'start': start_index,
					'num': min(self.search_page_size, 10)
				}
				
				search_url = "https://www.googleapis.com/customsearch/v1" + "?" + "&".join([
					f"{k}={v}" for k, v in params.items()
				])
				
				logger.info(f"Fetching page {pages_fetched + 1}/{self.continuous_pages} (start={start_index})")
				await asyncio.sleep(0.2)  # Rate limiting
				
				try:
					resp = await client.get(search_url)
					
					if resp.status_code == 400:
						logger.error(f"400 Bad Request: {resp.text}")
						break
					elif resp.status_code == 429:
						logger.warning("Rate limit hit, waiting 60 seconds...")
						await asyncio.sleep(60)
						continue
					
					resp.raise_for_status()
					data = resp.json()
					
					if "error" in data:
						error_info = data["error"]
						logger.error(f"API Error: {error_info.get('code')} - {error_info.get('message')}")
						break
					
					items = data.get("items", [])
					if not items:
						logger.info(f"No more results found at start={start_index}")
						break
					
					logger.info(f"Found {len(items)} results")
					pages_fetched += 1
					next_page = data.get("queries", {}).get("nextPage", [])
					if next_page:
						start_index = next_page[0].get("startIndex", start_index + len(items))
					else:
						start_index += len(items)
					
					# Process search results with social link extraction
					async for result in self._process_search_items(items, url_queue, namespace):
							yield result
						
					# Process crawl queue with social link extraction
					async for result in self._process_crawl_queue(url_queue, namespace):
						yield result
					
				except httpx.HTTPStatusError as e:
					if e.response.status_code == 403:
						logger.error("Search API quota exceeded")
						continue
					else:
						logger.error(f"Search API error {e.response.status_code}: {e}")
						await asyncio.sleep(10)
						continue
				except Exception as e:
					logger.error(f"Search error: {e}")
					await asyncio.sleep(10)
					continue
		
		finally:
			# await self._upsert_batch(namespace)
			await self._close_browser()
			logger.info(f"Completed continuous search - processed {pages_fetched} pages")

	async def _process_search_items(self, items: List[Dict], url_queue: Deque[str], namespace: str) -> AsyncGenerator[Result, None]:
		"""Process search results with social link extraction."""
		for item in items:
			link = item.get("link")
			snippet = item.get("snippet", "")
			pagemap = item.get("pagemap", {})

			# Extract URLs from snippet
			urls = []
			if link:
				urls.append(link)
			urls.extend(extract_urls_from_text(snippet))
			
			# Extract social links from snippet text and add to URLs
			snippet_social_links = extract_social_links_from_text(snippet)
			for platform_links in snippet_social_links.values():
				urls.extend(platform_links)
			
			# Process pagemap
			if isinstance(pagemap, dict):
				for key in ("cse_image", "cse_thumbnail"):
					for entry in pagemap.get(key, []) or []:
						if src := entry.get("src"):
							urls.append(src)
				for metas in pagemap.get("metatags", []) or []:
					if og := (metas.get("og:image") or metas.get("twitter:image")):
						urls.append(og)

			dedup_urls = list(dict.fromkeys(filter(None, urls)))

			# Process snippet paragraphs
			snippet_paragraphs = self.chunk_into_paragraphs(snippet)
			if snippet_paragraphs:
				snippet_links = [u for u in dedup_urls if not url_is_image(u) and not self._should_skip_url(u)]
				snippet_images = [u for u in dedup_urls if url_is_image(u) and not self._should_skip_url(u)]
				
				for paragraph in snippet_paragraphs:
					content_hash = self._hash_content(paragraph)
					if content_hash in self._content_hashes:
						continue
					self._content_hashes.add(content_hash)
					
					result = Result(
						data=paragraph, 
						links=snippet_links, 
						images=snippet_images
					)
					await self._add_to_upsert_buffer(result, namespace)
					self._print_result(result)
					yield result

				# Add links to crawl queue
				for u in snippet_links[:self.max_links_per_result]:
					if u not in self._processed_urls and not self._should_skip_url(u):
						url_queue.append(u)

	async def _process_crawl_queue(self, url_queue: Deque[str], namespace: str) -> AsyncGenerator[Result, None]:
		"""Process crawl queue with social link extraction."""
		crawl_batch = []
		while url_queue and len(crawl_batch) < 20:
			crawl_batch.append(url_queue.popleft())

		if crawl_batch:
			for i in range(0, len(crawl_batch), 8):
				slice_ = crawl_batch[i:i + 8]
				tasks = [self._scrape_url(u) for u in slice_]
				results = await asyncio.gather(*tasks, return_exceptions=True)
				
				for res in results:
					if isinstance(res, Exception) or not res:
						continue
					
					main_result, additional_chunks = res
					await self._add_to_upsert_buffer(main_result, namespace)
					self._print_result(main_result)
					yield main_result
					
					for chunk_r in additional_chunks:
						await self._add_to_upsert_buffer(chunk_r, namespace)
						self._print_result(chunk_r)
						yield chunk_r
						
						# Add more links to queue from scraped content
						for l in getattr(chunk_r, "links", [])[:5]:
							if not self._should_skip_url(l) and l not in self._processed_urls:
								url_queue.append(l)
				
				await asyncio.sleep(0.05)

	async def query_db(self, namespace: str, query: str, limit: int) -> AsyncGenerator[Result, None]:
		"""Optimized database querying with social links."""
		try:
			results = await self.vector.query(
				namespace=namespace, 
				input=query, 
				model="gemini-embedding-001", 
				top_k=limit
			)
			for item in results.data:
				try:
					metadata = item.get("metadata", {})
					db_result = Result(**metadata)
					self._print_result(db_result)
					yield db_result
				except Exception as e:
					logger.error(f"DB result error: {e}")
					continue
		except Exception as e:
			logger.error(f"Query DB error: {e}")

	async def scrape_social_links_only(self, urls: List[str]) -> Dict[str, List[str]]:
		"""Dedicated method to scrape social links from a list of URLs and return them as regular links."""
		social_results = {}
		
		async def scrape_single_url(url: str) -> Tuple[str, List[str]]:
			try:
				social_links = await self._scrape_page_for_social_links(url)
				# Flatten social links into a single list
				all_social_urls = []
				for platform_links in social_links.values():
					all_social_urls.extend(platform_links)
				return url, list(set(all_social_urls))  # Deduplicate
			except Exception as e:
				logger.debug(f"Failed to scrape social links from {url}: {e}")
				return url, []
		
		# Process URLs in batches
		for i in range(0, len(urls), 10):
			batch = urls[i:i + 10]
			tasks = [scrape_single_url(url) for url in batch]
			results = await asyncio.gather(*tasks, return_exceptions=True)
			
			for result in results:
				if isinstance(result, Exception):
					continue
				url, social_urls = result
				if social_urls:
					social_results[url] = social_urls
			
			await asyncio.sleep(0.1)  # Rate limiting
		
		return social_results

	async def exec(self, namespace: str, base_query: str, depth: int = 10) -> AsyncGenerator[Result, None]:
		"""Continuously discover and scrape social profiles through multiple search iterations."""
		discovered_profiles = set()
		search_queries = deque([base_query])
		depth_level = 0
		
		logger.info(f"Starting continuous social discovery with depth {depth}")
		
		while search_queries and depth_level < depth:
			current_query = search_queries.popleft()
			logger.info(f"Processing query at depth {depth_level}: '{current_query}'")
			
			# Perform search and scraping
			async for result in self.run(namespace, current_query):
				yield result
				
				# Extract social links from the links field and add new search queries
				links = getattr(result, 'links', [])
				for link in links:
					# Check if link is a social profile
					for platform, pattern in SOCIAL_PATTERNS.items():
						if pattern.match(link):
							if link not in discovered_profiles:
								discovered_profiles.add(link)
								
								# Extract potential search terms from social URLs
								parsed = urlparse(link)
								path_parts = parsed.path.strip('/').split('/')
								if path_parts and path_parts[0]:
									# Add username/company name as new search query
									potential_query = path_parts[0].replace('-', ' ').replace('_', ' ')
									if len(potential_query) > 2 and potential_query not in search_queries:
										search_queries.append(potential_query)
										logger.debug(f"Added new search query: '{potential_query}' from {link}")
			
			depth_level += 1
			await asyncio.sleep(2)  # Prevent overwhelming the API
	
	async def play(self, namespace: str, query:str, limit:int):
		results:list[Result] = []
		async for result in self.exec(namespace, query, limit):
			results.append(result)
		return results