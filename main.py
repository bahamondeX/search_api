from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks, Query as QueryParam
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union
import torch
from PIL import Image
import io
import asyncio
import os
from contextlib import asynccontextmanager
import numpy as np
from transformers.utils.import_utils import is_flash_attn_2_available
from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
import logging
from dataclasses import dataclass
from service import Service as CrawlerService  # Your existing crawler
import json

logger = logging.getLogger(__name__)

# Models
class SearchQuery(BaseModel):
    query: str = Field(..., description="Search query text")
    limit: int = Field(default=10, ge=1, le=100, description="Max results")
    namespace: str = Field(default="default", description="Vector namespace")

class ImageSearchQuery(BaseModel):
    query: str = Field(..., description="Query to search images")
    limit: int = Field(default=10, ge=1, le=50)
    namespace: str = Field(default="images", description="Image namespace")

class CrawlerQuery(BaseModel):
    query: str = Field(..., description="Search query for crawling")
    namespace: str = Field(default="crawler", description="Namespace for crawled data")
    limit: int = Field(default=50, ge=10, le=500, description="Pages to crawl")

class MultimodalQuery(BaseModel):
    text_query: str = Field(..., description="Text search query")
    image_query: Optional[str] = Field(None, description="Image search query")
    text_limit: int = Field(default=10, ge=1, le=50)
    image_limit: int = Field(default=5, ge=1, le=20)
    text_namespace: str = Field(default="default")
    image_namespace: str = Field(default="images")

class SocialCrawlRequest(BaseModel):
    urls: List[str] = Field(..., description="URLs to extract social links from")

class SearchResult(BaseModel):
    type: str = Field(..., description="Result type: text, image, or crawled")
    content: Union[str, Dict[str, Any]] = Field(..., description="Result content")
    score: float = Field(..., description="Similarity score")
    metadata: Dict[str, Any] = Field(default_factory=dict)

class MultimodalResult(BaseModel):
    text_results: List[SearchResult] = Field(default_factory=list)
    image_results: List[SearchResult] = Field(default_factory=list)
    total_results: int = Field(default=0)

@dataclass
class ImageEmbedding:
    embedding: np.ndarray
    metadata: Dict[str, Any]
    image_path: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    model_manager = ModelManager()
    await model_manager.initialize()
    app.state.model_manager = model_manager
    logger.info("API started successfully")
    yield
    # Shutdown
    logger.info("API shutting down")

class ModelManager:
    """Singleton model manager for multimodal embeddings"""
    _instance = None
    _model = None
    _processor = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    async def initialize(self, model_name: str = "nomic-ai/colnomic-embed-multimodal-7b"):
        """Initialize models lazily"""
        if self._model is None:
            try:
                self._model = ColQwen2_5.from_pretrained(
                    model_name,
                    torch_dtype=torch.bfloat16,
                    device_map="cuda:0" if torch.cuda.is_available() else "cpu",
                    attn_implementation="flash_attention_2" if is_flash_attn_2_available() else None,
                ).eval()
                
                self._processor = ColQwen2_5_Processor.from_pretrained(model_name)
                logger.info(f"Initialized model: {model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize model: {e}")
                raise
    
    @property
    def model(self):
        return self._model
    
    @property 
    def processor(self):
        return self._processor
    
    async def embed_images(self, images: List[Image.Image]) -> torch.Tensor:
        """Generate embeddings for images"""
        if not self._model:
            await self.initialize()
        
        batch_images = self._processor.process_images(images).to(self._model.device)
        with torch.no_grad():
            embeddings = self._model(**batch_images)
        return embeddings
    
    async def embed_queries(self, queries: List[str]) -> torch.Tensor:
        """Generate embeddings for text queries"""
        if not self._model:
            await self.initialize()
            
        batch_queries = self._processor.process_queries(queries).to(self._model.device)
        with torch.no_grad():
            embeddings = self._model(**batch_queries)
        return embeddings
    
    def calculate_scores(self, query_embeddings: torch.Tensor, image_embeddings: torch.Tensor) -> torch.Tensor:
        """Calculate similarity scores between queries and images"""
        return self._processor.score_multi_vector(query_embeddings, image_embeddings)

class ImageSearchEngine:
    """Image search engine with multimodal embeddings"""
    
    def __init__(self):
        self.model_manager = ModelManager()
        self.image_store: Dict[str, List[ImageEmbedding]] = {}
    
    async def index_images(self, namespace: str, images: List[Image.Image], metadata_list: List[Dict[str, Any]]):
        """Index images with embeddings"""
        embeddings = await self.model_manager.embed_images(images)
        
        if namespace not in self.image_store:
            self.image_store[namespace] = []
        
        for i, (embedding, metadata) in enumerate(zip(embeddings, metadata_list)):
            self.image_store[namespace].append(ImageEmbedding(
                embedding=embedding.cpu().numpy(),
                metadata=metadata,
                image_path=metadata.get('path', f'image_{i}')
            ))
    
    async def search_images(self, namespace: str, query: str, limit: int = 10) -> List[SearchResult]:
        """Search images using text query"""
        if namespace not in self.image_store:
            return []
        
        query_embeddings = await self.model_manager.embed_queries([query])
        results = []
        
        for img_emb in self.image_store[namespace]:
            # Convert back to tensor for scoring
            img_tensor = torch.from_numpy(img_emb.embedding).unsqueeze(0)
            scores = self.model_manager.calculate_scores(query_embeddings, img_tensor)
            score = float(scores[0, 0])
            
            results.append(SearchResult(
                type="image",
                content={"image_path": img_emb.image_path, "metadata": img_emb.metadata},
                score=score,
                metadata=img_emb.metadata
            ))
        
        # Sort by score and limit
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]

class MultimodalSearchAPI:
    """Main API class combining text, image, and crawler services"""
    
    def __init__(self):
        self.app = FastAPI(
            title="Multimodal Search API",
            description="Combined text, image search and web crawler with multimodal embeddings",
            version="1.0.0",
            lifespan=lifespan
        )
        
        self.crawler = CrawlerService(max_concurrent=10, upsert_batch_size=20)
        self.image_engine = ImageSearchEngine()
        self.setup_routes()
        
    def setup_routes(self):
        """Setup all API routes"""
        
        @self.app.get("/health")
        async def health():
            return {"status": "healthy", "models_loaded": hasattr(self.app.state, 'model_manager')}
        
        @self.app.post("/search/text", response_model=List[SearchResult])
        async def search_text(query: SearchQuery) -> List[SearchResult]:
            """Search text content using vector similarity"""
            try:
                results = []
                async for result in self.crawler.query_db(query.namespace, query.query, query.limit):
                    results.append(SearchResult(
                        type="text",
                        content=result.data,
                        score=1.0,  # Crawler doesn't return scores
                        metadata={"links": result.links, "images": result.images}
                    ))
                return results
            except Exception as e:
                logger.error(f"Text search failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/search/images", response_model=List[SearchResult])
        async def search_images(query: ImageSearchQuery) -> List[SearchResult]:
            """Search images using text query and multimodal embeddings"""
            try:
                return await self.image_engine.search_images(query.namespace, query.query, query.limit)
            except Exception as e:
                logger.error(f"Image search failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/search/multimodal", response_model=MultimodalResult)
        async def search_multimodal(query: MultimodalQuery) -> MultimodalResult:
            """Combined text and image search"""
            try:
                # Run searches concurrently
                text_task = asyncio.create_task(self._search_text_internal(query))
                image_task = asyncio.create_task(self._search_images_internal(query))
                
                text_results, image_results = await asyncio.gather(text_task, image_task)
                
                return MultimodalResult(
                    text_results=text_results,
                    image_results=image_results,
                    total_results=len(text_results) + len(image_results)
                )
            except Exception as e:
                logger.error(f"Multimodal search failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/crawl/start")
        async def start_crawl(query: CrawlerQuery, background_tasks: BackgroundTasks):
            """Start web crawling in background"""
            try:
                background_tasks.add_task(self._run_crawler, query)
                return {"status": "crawling_started", "query": query.query, "namespace": query.namespace}
            except Exception as e:
                logger.error(f"Crawl start failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/images/upload")
        async def upload_images(
            files: List[UploadFile] = File(...),
            namespace: str = QueryParam(default="images"),
            metadata: str = QueryParam(default="{}")
        ):
            """Upload and index images"""
            try:
                images = []
                metadata_list = []
                base_metadata = json.loads(metadata)
                
                for i, file in enumerate(files):
                    if not file.content_type.startswith("image/"):
                        continue
                    
                    content = await file.read()
                    image = Image.open(io.BytesIO(content)).convert("RGB")
                    images.append(image)
                    
                    file_metadata = {**base_metadata, "filename": file.filename, "index": i}
                    metadata_list.append(file_metadata)
                
                if images:
                    await self.image_engine.index_images(namespace, images, metadata_list)
                
                return {"indexed": len(images), "namespace": namespace}
            except Exception as e:
                logger.error(f"Image upload failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/namespaces")
        async def list_namespaces():
            """List available namespaces"""
            return {
                "image_namespaces": list(self.image_engine.image_store.keys()),
                "total_images": sum(len(imgs) for imgs in self.image_engine.image_store.values())
            }
        
        @self.app.post("/crawl/social")
        async def crawl_social_links(request: SocialCrawlRequest):
            """Extract social media links from URLs"""
            try:
                social_results = await self.crawler.scrape_social_links_only(request.urls)
                return {"social_links": social_results, "total_urls_processed": len(request.urls)}
            except Exception as e:
                logger.error(f"Social crawl failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
    
    async def _search_text_internal(self, query: MultimodalQuery) -> List[SearchResult]:
        """Internal text search method"""
        results = []
        try:
            async for result in self.crawler.query_db(query.text_namespace, query.text_query, query.text_limit):
                results.append(SearchResult(
                    type="text",
                    content=result.data,
                    score=1.0,
                    metadata={"links": getattr(result, 'links', []), "images": getattr(result, 'images', [])}
                ))
        except Exception as e:
            logger.error(f"Internal text search failed: {e}")
        return results
    
    async def _search_images_internal(self, query: MultimodalQuery) -> List[SearchResult]:
        """Internal image search method"""
        if not query.image_query:
            return []
        
        try:
            return await self.image_engine.search_images(query.image_namespace, query.image_query, query.image_limit)
        except Exception as e:
            logger.error(f"Internal image search failed: {e}")
            return []
    
    async def _run_crawler(self, query: CrawlerQuery):
        """Background crawler task"""
        try:
            results = []
            async for result in self.crawler.run(query.namespace, query.query, query.limit):
                results.append(result)
            logger.info(f"Crawl completed: {len(results)} results for query '{query.query}'")
        except Exception as e:
            logger.error(f"Background crawl failed: {e}")

# Factory function
def create_app() -> FastAPI:
    """Create and configure the FastAPI app"""
    api = MultimodalSearchAPI()
    return api.app

# CLI runner
if __name__ == "__main__":
    import uvicorn
    
    app = create_app()
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8888,
        reload=False,
        workers=1,  # Single worker for model consistency
        log_level="info"
    )

# Usage example:
"""
# Start server
python api.py

# Text search
curl -X POST "http://localhost:8000/search/text" \
     -H "Content-Type: application/json" \
     -d '{"query": "artificial intelligence", "limit": 10}'

# Upload images
curl -X POST "http://localhost:8000/images/upload" \
     -F "files=@image1.jpg" \
     -F "files=@image2.jpg" \
     -F "namespace=products"

# Image search
curl -X POST "http://localhost:8000/search/images" \
     -H "Content-Type: application/json" \
     -d '{"query": "red car", "namespace": "products", "limit": 5}'

# Multimodal search
curl -X POST "http://localhost:8000/search/multimodal" \
     -H "Content-Type: application/json" \
     -d '{"text_query": "AI research", "image_query": "neural network diagram", "text_limit": 10, "image_limit": 5}'

# Start crawling
curl -X POST "http://localhost:8000/crawl/start" \
     -H "Content-Type: application/json" \
     -d '{"query": "machine learning", "namespace": "ml_content", "limit": 100}'

# Social crawl
curl -X POST "http://localhost:8000/crawl/social" \
     -H "Content-Type: application/json" \
     -d '{"urls": ["https://example.com", "https://company.com"]}'
"""