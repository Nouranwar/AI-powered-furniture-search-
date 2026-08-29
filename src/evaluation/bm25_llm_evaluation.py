import asyncio
import json
import logging
import math
import time
from typing import List, Dict

import numpy as np

from src.LLM.LLM_providers.cohere_provider import CohereProvider
from src.config.settings import settings

from src.retrieval.bm25_retriever import FurnitureBM25Retriever
from src.SqliteDatabase.sqliteDatabase import furnitureCRUD


# ============================================================
# CONFIGURATION
# ============================================================

TOP_K = 10
JUDGE_BATCH_SIZE = 3
METRIC_K = 5
HIT_RELEVANCE_THRESHOLD = 2
OUTPUT_FILE = "bm25_cohere_evaluation_results.txt"
MAX_RETRIES = 2
INITIAL_RETRY_DELAY = 5
BATCH_DELAY = 2


# ============================================================
# QUERIES
# ============================================================

QUERIES = [
    "Scandinavian wooden chair",
    "Minimalist wooden office desk",
    "Industrial metal chair",
    "Modern metal coffee table",
    "Modern wooden coffee table",
    "Scandinavian wooden coffee table",
    "Minimalist leather sofa",
    "Modern office desk",
    "Classic dining table",
    "Scandinavian office chair",
]


# ============================================================
# SETUP - FIXED ENCODING
# ============================================================

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================
# HELPERS
# ============================================================

def product_text(product: dict):
    return (
        f"ID: {product['id']}\n"
        f"Name: {product.get('name', '')}\n"
        f"Category: {product.get('category', '')}\n"
        f"Material: {product.get('material', '')}\n"
        f"Style: {product.get('style', '')}\n"
    )


# ============================================================
# BUILD PROMPTS - WITH EXAMPLES
# ============================================================

def build_batch_prompt(query: str, products: list) -> str:
    """Build prompt with examples for better understanding"""
    products_text = ""
    for i, p in enumerate(products, 1):
        products_text += f"PRODUCT {i}\n{product_text(p)}\n\n"
    
    return f"""
Query: {query}

Products:
{products_text}

For each product, check these three things INDEPENDENTLY:
1. Category: Does the product belong to the requested category?
2. Material: Does the product use the requested material?
3. Style: Does the product match the requested style?

============================================================
UNDERSTANDING CATEGORIES - READ THE NAME:
============================================================
- A product named "Chair MON450" with category "chairs-2" is still a CHAIR
- A product named "Coffee Table" with category "table" is a COFFEE TABLE
- A product named "L-Shape Sofa" with category "l-shape" is a SOFA
- A product named "Modern Desk" with category "staff-desk" is a DESK

The NAME tells you what the product really is.

============================================================
UNDERSTANDING MATERIALS:
============================================================
- "Mdf wood", "beech wood", "oak", "natural wood" = WOOD
- "Steel", "iron", "metal" = METAL
- "Leather", "imported leather" = LEATHER

============================================================
STYLE IS INDEPENDENT:
============================================================
- Even if Category and Material don't match, Style can still match
- Example: A wooden Minimalist sofa → Style matches "Minimalist"

Return ONLY this JSON (no other text):
{{
  "results": [
    {{
      "id": "PRODUCT_ID",
      "category_match": true,
      "material_match": true,
      "style_match": true
    }}
  ]
}}
"""


def build_single_prompt(query: str, product: dict) -> str:
    """Build prompt for single product"""
    return f"""
Query: {query}

Product:
{product_text(product)}

Check these three things INDEPENDENTLY:
1. Category: Does it match the category requested? (read the NAME!)
2. Material: Does it use the requested material? (MDF = wood, steel = metal)
3. Style: Does it match the requested style?

EXAMPLES:
- "Chair" with category "chairs-2" = CATEGORY MATCH
- "Coffee Table" with category "table" = CATEGORY MATCH
- "L-Shape Sofa" with category "l-shape" = CATEGORY MATCH

Return ONLY this JSON:
{{
  "results": [
    {{
      "id": "{str(product['id'])}",
      "category_match": true,
      "material_match": true,
      "style_match": true
    }}
  ]
}}
"""


# ============================================================
# PARSE LLM RESPONSE
# ============================================================

def parse_llm_response(content: str) -> List[Dict]:
    """Parse LLM response and extract results"""
    content = content.strip()
    
    if content.startswith("```"):
        content = content.replace("```json", "").replace("```", "").strip()
    
    try:
        data = json.loads(content)
        return data.get("results", [])
    except json.JSONDecodeError as e:
        logger.error(f"JSON parse error: {e}")
        return []


# ============================================================
# EVALUATE SINGLE PRODUCT (RETRY)
# ============================================================

def evaluate_single_product(provider, query, product: dict, max_retries: int = 2) -> Dict:
    """Evaluate a single product with retry logic"""
    product_id = str(product['id'])
    prompt = build_single_prompt(query, product)
    
    for attempt in range(max_retries):
        try:
            response = provider.generateText(prompt, temperature=0.1, max_tokens=300)
            results = parse_llm_response(response.content.strip())
            
            for item in results:
                if str(item.get("id", "")) == product_id:
                    category = item.get("category_match", False) is True
                    material = item.get("material_match", False) is True
                    style = item.get("style_match", False) is True
                    score = int(category) + int(material) + int(style)
                    
                    logger.info(f"Retry succeeded for product {product_id}")
                    return {
                        "relevance": score,
                        "category_match": category,
                        "material_match": material,
                        "style_match": style,
                        "reasoning": f"Category: {category}, Material: {material}, Style: {style}"
                    }
            
            logger.warning(f"Product {product_id} not in retry response, attempt {attempt + 1}")
            
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error in retry for {product_id}: {e}")
        except Exception as e:
            if "429" in str(e):
                time.sleep(INITIAL_RETRY_DELAY * (attempt + 1))
                continue
            logger.warning(f"Retry error for {product_id}: {e}")
        
        time.sleep(1)
    
    logger.warning(f"All retries failed for product {product_id}")
    return {
        "relevance": 0,
        "category_match": False,
        "material_match": False,
        "style_match": False,
        "reasoning": "Fallback - retry failed"
    }


# ============================================================
# LLM JUDGE - WITH RETRY
# ============================================================

def judge_batch(provider, query, products: list):
    """Judge a batch of products with retry for missing products"""
    
    prompt = build_batch_prompt(query, products)
    
    for attempt in range(MAX_RETRIES):
        try:
            response = provider.generateText(prompt, temperature=0.1, max_tokens=700)
            results = parse_llm_response(response.content.strip())
            
            matches = {}
            for item in results:
                pid = str(item.get("id", ""))
                if pid:
                    category = item.get("category_match", False) is True
                    material = item.get("material_match", False) is True
                    style = item.get("style_match", False) is True
                    score = int(category) + int(material) + int(style)
                    
                    matches[pid] = {
                        "relevance": score,
                        "category_match": category,
                        "material_match": material,
                        "style_match": style,
                        "reasoning": f"Category: {category}, Material: {material}, Style: {style}"
                    }
            
            # Check for missing products
            missing_products = []
            for p in products:
                pid = str(p['id'])
                if pid not in matches:
                    missing_products.append(p)
            
            if missing_products:
                logger.warning(f"Missing {len(missing_products)} products in batch. Retrying individually...")
                
                for p in missing_products:
                    pid = str(p['id'])
                    result = evaluate_single_product(provider, query, p)
                    matches[pid] = result
            
            # Final fallback
            for p in products:
                pid = str(p['id'])
                if pid not in matches:
                    logger.warning(f"Final fallback for product {pid}")
                    matches[pid] = {
                        "relevance": 0,
                        "category_match": False,
                        "material_match": False,
                        "style_match": False,
                        "reasoning": "Fallback - final"
                    }
            
            return matches
            
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error in batch: {e}")
            logger.info("Falling back to individual evaluation for all products")
            matches = {}
            for p in products:
                pid = str(p['id'])
                result = evaluate_single_product(provider, query, p)
                matches[pid] = result
            return matches
            
        except Exception as e:
            if "429" in str(e):
                delay = INITIAL_RETRY_DELAY * (attempt + 1)
                logger.warning(f"Rate limit. Retrying in {delay}s...")
                time.sleep(delay)
                continue
            
            logger.error(f"Batch evaluation error: {e}")
            matches = {}
            for p in products:
                pid = str(p['id'])
                result = evaluate_single_product(provider, query, p)
                matches[pid] = result
            return matches
    
    logger.error("Max retries reached for batch. Using individual evaluation.")
    matches = {}
    for p in products:
        pid = str(p['id'])
        result = evaluate_single_product(provider, query, p)
        matches[pid] = result
    return matches


# ============================================================
# SEARCH
# ============================================================

def raw_search(retriever: FurnitureBM25Retriever, query: str, top_k: int) -> list[dict]:
    """
    Search BM25 directly. Tokenisation mirrors record_to_string(): 
    lowercase + whitespace split only.
    """
    query_tokens = query.lower().split()
    scores = retriever.bm25.get_scores(query_tokens)

    valid_results = [
        (record, score)
        for record, score in zip(retriever.records, scores)
        if score > 0
    ]

    valid_results.sort(key=lambda x: x[1], reverse=True)
    top = valid_results[:top_k]

    return [
        {
            "id": record.id,
            "name": record.name,
            "category": record.category,
            "material": record.material,
            "style": record.style,
            "price": record.price,
            "bm25_score": round(float(score), 4),
        }
        for record, score in top
    ]


# ============================================================
# METRICS
# ============================================================

def reciprocal_rank(scores):
    for i, s in enumerate(scores, 1):
        if s >= HIT_RELEVANCE_THRESHOLD:
            return 1.0 / i
    return 0.0

def hit_at_5(scores):
    return float(any(s >= HIT_RELEVANCE_THRESHOLD for s in scores[:METRIC_K]))

def dcg(scores):
    return sum((2**s - 1) / math.log2(i + 1) for i, s in enumerate(scores, 1))

def ndcg_at_5(scores):
    actual = scores[:METRIC_K]
    if not actual:
        return 0.0
    ideal = sorted(actual, reverse=True)
    actual_dcg = dcg(actual)
    ideal_dcg = dcg(ideal)
    return actual_dcg / ideal_dcg if ideal_dcg else 0.0


# ============================================================
# MAIN
# ============================================================

async def evaluate():
    # Build BM25 index
    logger.info("Loading BM25 index...")
    retriever = FurnitureBM25Retriever.__new__(FurnitureBM25Retriever)
    retriever.crud = furnitureCRUD()
    retriever.build_index()
    logger.info(f"BM25 index built: {len(retriever.records)} furniture records loaded.")
    
    provider = CohereProvider(api_key=settings.COHERE_API_KEY)
    
    all_mrr, all_ndcg, all_hit = [], [], []
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("BM25 LLM-AS-A-JUDGE EVALUATION\n" + "="*80 + "\n\n")
        f.write("METHOD: Pure LLM intelligence with examples\n")
        f.write("Each attribute evaluated INDEPENDENTLY\n")
        f.write(f"JUDGE_BATCH_SIZE: {JUDGE_BATCH_SIZE}\n")
        f.write(f"MAX_RETRIES: {MAX_RETRIES}\n")
        f.write(f"BATCH_DELAY: {BATCH_DELAY}s\n\n")
        
        for test_num, query in enumerate(QUERIES, 1):
            f.write(f"\n{'='*80}\nTEST {test_num}\n{'='*80}\nQuery: {query}\n")
            
            results = raw_search(retriever, query, top_k=TOP_K)
            if not results:
                all_mrr.append(0)
                all_ndcg.append(0)
                all_hit.append(0)
                f.write("\nNo results found.\n")
                continue
            
            # Judge
            all_scores = {}
            for i in range(0, len(results), JUDGE_BATCH_SIZE):
                batch = results[i:i+JUDGE_BATCH_SIZE]
                logger.info(f"Processing batch {i//JUDGE_BATCH_SIZE + 1} with {len(batch)} products for query '{query}'")
                batch_scores = judge_batch(provider, query, batch)
                all_scores.update(batch_scores)
                
                if i + JUDGE_BATCH_SIZE < len(results):
                    logger.info(f"Waiting {BATCH_DELAY}s before next batch...")
                    await asyncio.sleep(BATCH_DELAY)
            
            # Build scores
            scores = []
            for r in results:
                pid = str(r['id'])
                score = all_scores.get(pid, {}).get("relevance", 0)
                scores.append(score)
            
            # Write results
            f.write("\nRESULTS:\n" + "-"*80 + "\n")
            for rank, r in enumerate(results, 1):
                pid = str(r['id'])
                data = all_scores.get(pid, {})
                score = data.get("relevance", 0)
                category = data.get("category_match", False)
                material = data.get("material_match", False)
                style = data.get("style_match", False)
                reasoning = data.get("reasoning", "")
                
                f.write(f"\nRank {rank}: {r.get('name', '')}\n")
                f.write(f"  Category: {r.get('category', '')}\n")
                f.write(f"  Material: {r.get('material', '')}\n")
                f.write(f"  Style: {r.get('style', '')}\n")
                f.write(f"  Category Match: {category}\n")
                f.write(f"  Material Match: {material}\n")
                f.write(f"  Style Match: {style}\n")
                f.write(f"  Score: {score}/3\n")
                f.write(f"  Reasoning: {reasoning}\n")
                f.write(f"  BM25 Score: {r.get('bm25_score', 0):.4f}\n")
            
            # Metrics
            mrr = reciprocal_rank(scores)
            ndcg = ndcg_at_5(scores)
            hit = hit_at_5(scores)
            all_mrr.append(mrr)
            all_ndcg.append(ndcg)
            all_hit.append(hit)
            
            f.write(f"\nMETRICS:\n")
            f.write(f"MRR: {mrr:.4f}\n")
            f.write(f"NDCG@5: {ndcg:.4f}\n")
            f.write(f"Hit@5: {hit:.4f}\n")
            
            # Distribution
            f.write(f"\nRELEVANCE DISTRIBUTION:\n")
            dist = {0: 0, 1: 0, 2: 0, 3: 0}
            for s in scores:
                dist[s] = dist.get(s, 0) + 1
            for s in range(4):
                count = dist.get(s, 0)
                pct = (count / len(scores)) * 100 if scores else 0
                f.write(f"  Score {s}: {count} ({pct:.1f}%)\n")
        
        # Final
        f.write(f"\n{'='*80}\nFINAL RESULTS\n{'='*80}\n")
        f.write(f"Average MRR: {np.mean(all_mrr):.4f}\n")
        f.write(f"Average NDCG@5: {np.mean(all_ndcg):.4f}\n")
        f.write(f"Average Hit@5: {np.mean(all_hit):.4f}\n")
    
    print(f"\nDone! Results saved to {OUTPUT_FILE}")
    print(f"Average MRR: {np.mean(all_mrr):.4f}")
    print(f"Average NDCG@5: {np.mean(all_ndcg):.4f}")
    print(f"Average Hit@5: {np.mean(all_hit):.4f}")


if __name__ == "__main__":
    asyncio.run(evaluate())

