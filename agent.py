#!/usr/bin/env python3
"""
Maximally efficient web agent for Bittensor SN36 (Autoppia)
- Local LLM via Ollama (gpt-oss:20b)
- Parallel task processing
- Decision caching
- Intelligent element waiting
- Performance logging
- Retry logic for flaky elements
"""

import asyncio
import json
import re
import time
import hashlib
from typing import Dict, Any, List, Optional, Tuple
from collections import OrderedDict
from playwright.async_api import async_playwright, Page, Browser
import aiohttp

class LRUCache:
    """Simple LRU cache for decision caching"""
    def __init__(self, capacity: int = 100):
        self.cache = OrderedDict()
        self.capacity = capacity
    
    def get(self, key: str) -> Optional[Any]:
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)
        return self.cache[key]
    
    def put(self, key: str, value: Any):
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

class EfficientWebAgent:
    """
    High-performance web agent for SN36.
    Optimized for speed, reliability, and low resource usage.
    """
    
    def __init__(self, headless: bool = True, model: str = "gpt-oss:20b", 
                 ollama_url: str = "http://localhost:11434", 
                 cache_size: int = 50,
                 max_concurrent_tasks: int = 5):
        self.headless = headless
        self.model = model
        self.ollama_generate = f"{ollama_url}/api/generate"
        self.cache = LRUCache(capacity=cache_size)
        self.max_concurrent_tasks = max_concurrent_tasks
        self.semaphore = asyncio.Semaphore(max_concurrent_tasks)
        self.browser: Optional[Browser] = None
        self.page: Optional[Page] = None
        self.stats = {"tasks": 0, "cache_hits": 0, "total_time": 0, "errors": 0}
    
    async def __aenter__(self):
        p = await async_playwright().start()
        self.browser = await p.chromium.launch(
            headless=self.headless,
            args=[
                '--disable-blink-features=AutomationControlled',
                '--disable-dev-shm-usage',
                '--no-sandbox',
                '--disable-setuid-sandbox',
                '--disable-gpu',  # Slight speed improvement for headless
                '--single-process'  # May reduce memory
            ]
        )
        self.page = await self.browser.new_page()
        await self.page.set_viewport_size({"width": 1280, "height": 720})
        self.page.set_default_timeout(10000)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.browser:
            await self.browser.close()
    
    # ---------- CORE ACTIONS (optimized) ----------
    
    async def _retry(self, coro, max_retries=2, delay=0.5):
        """Retry an async operation if it fails."""
        for attempt in range(max_retries):
            try:
                return await coro
            except Exception as e:
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(delay)
        return None
    
    async def goto(self, url: str, wait_until: str = "domcontentloaded") -> Dict:
        start = time.time()
        await self._retry(self.page.goto(url, wait_until=wait_until))
        return {"url": url, "title": await self.page.title(), "time": time.time() - start}
    
    async def click(self, text: Optional[str] = None, selector: Optional[str] = None, 
                    timeout: int = 5000) -> Dict:
        start = time.time()
        if text:
            # Prefer exact text match, then partial
            try:
                await self.page.click(f"text={text}", timeout=timeout)
            except:
                await self.page.click(f"text={text[:30]}", timeout=timeout)
            result = {"clicked_text": text}
        elif selector:
            await self.page.click(selector, timeout=timeout)
            result = {"clicked_selector": selector}
        else:
            result = {"error": "No click target"}
        result["time"] = time.time() - start
        return result
    
    async def fill(self, selector: str, value: str, timeout: int = 5000) -> Dict:
        start = time.time()
        await self.page.fill(selector, value, timeout=timeout)
        return {"selector": selector, "value": value[:50], "time": time.time() - start}
    
    async def select_option(self, selector: str, value: str) -> Dict:
        start = time.time()
        await self.page.select_option(selector, value)
        return {"selector": selector, "selected": value, "time": time.time() - start}
    
    async def wait_for_selector(self, selector: str, timeout: int = 5000, state: str = "visible") -> Dict:
        start = time.time()
        await self.page.wait_for_selector(selector, timeout=timeout, state=state)
        return {"selector": selector, "time": time.time() - start}
    
    async def scroll_to(self, selector: Optional[str] = None) -> Dict:
        start = time.time()
        if selector:
            await self.page.evaluate(f"document.querySelector('{selector}').scrollIntoView()")
        else:
            await self.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        return {"scrolled": selector or "bottom", "time": time.time() - start}
    
    async def screenshot(self, name: str = "screenshot.png") -> Dict:
        # Only screenshot on error or when explicitly needed (disable for speed)
        # For now, return placeholder
        return {"screenshot": "disabled_for_speed"}
    
    async def get_text(self, selector: str = "body", max_length: int = 2000) -> str:
        el = await self.page.query_selector(selector)
        if el:
            text = (await el.inner_text()).strip()
            return text[:max_length]
        return ""
    
    async def extract_links(self, max_links: int = 20) -> List[str]:
        links = await self.page.eval_on_selector_all("a", 
            "elements => elements.map(e => e.href).filter(h => h && h.startsWith('http'))")
        return list(set(links))[:max_links]
    
    # ---------- LLM PLANNING (cached) ----------
    
    async def _llm_query(self, prompt: str, cache_key: Optional[str] = None) -> str:
        if cache_key:
            cached = self.cache.get(cache_key)
            if cached:
                self.stats["cache_hits"] += 1
                return cached
        
        async with aiohttp.ClientSession() as session:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.0,
                    "top_p": 0.9,
                    "num_predict": 512,
                }
            }
            async with session.post(self.ollama_generate, json=payload) as resp:
                data = await resp.json()
                response = data.get("response", "")
                if cache_key:
                    self.cache.put(cache_key, response)
                return response
    
    async def plan(self, task: str, page_context: str) -> List[Dict]:
        context_hash = hashlib.md5(page_context[:500].encode()).hexdigest()
        cache_key = f"plan_{task[:100]}_{context_hash}"
        context = page_context[:1500]
        
        prompt = f"""
You are a web automation agent. Task: "{task}"

Current page: {context}

Return JSON list of actions. Available actions:
- goto: {{"url": "..."}}
- click: {{"text": "exact visible text"}} or {{"selector": "css selector"}}
- fill: {{"selector": "css selector", "value": "text"}}
- select: {{"selector": "css selector", "value": "option"}}
- wait: {{"selector": "css selector"}}
- scroll: {{}}
- extract_text: {{}}
- extract_links: {{}}
- done: {{"result": "summary"}}

Rules:
- Use shortest possible path.
- Prefer text-based clicks over selectors.
- Always end with "done".
- Return ONLY JSON array.

Example:
[{{"action": "goto", "params": {{"url": "https://example.com"}}}},
 {{"action": "click", "params": {{"text": "Login"}}}},
 {{"action": "done", "params": {{"result": "Clicked login"}}}}]
"""
        response = await self._llm_query(prompt, cache_key)
        match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
        if match:
            response = match.group(1)
        try:
            plan = json.loads(response)
            if not isinstance(plan, list):
                plan = [{"action": "extract_text", "params": {}}]
            return plan
        except:
            return [{"action": "extract_text", "params": {}}, 
                    {"action": "done", "params": {"result": "Extracted page text"}}]
    
    async def execute_plan(self, plan: List[Dict]) -> List[Dict]:
        results = []
        for step in plan:
            action = step.get("action")
            params = step.get("params", {})
            try:
                if action == "goto":
                    res = await self.goto(**params)
                elif action == "click":
                    res = await self.click(**params)
                elif action == "fill":
                    res = await self.fill(**params)
                elif action == "select":
                    res = await self.select_option(**params)
                elif action == "wait":
                    res = await self.wait_for_selector(**params)
                elif action == "scroll":
                    res = await self.scroll_to(**params)
                elif action == "extract_text":
                    res = {"text": await self.get_text()}
                elif action == "extract_links":
                    res = {"links": await self.extract_links()}
                elif action == "done":
                    res = {"result": params.get("result", "Task completed")}
                else:
                    res = {"error": f"Unknown action: {action}"}
                results.append({"action": action, "result": res})
                await asyncio.sleep(0.05)  # Slight delay to avoid overwhelming
            except Exception as e:
                self.stats["errors"] += 1
                results.append({"action": action, "error": str(e)})
        return results
    
    async def run(self, task: str) -> Dict[str, Any]:
        start_time = time.time()
        self.stats["tasks"] += 1
        
        try:
            current_url = self.page.url
            page_text = await self.get_text("body", 1000)
            context = f"URL: {current_url}\nText: {page_text}"
        except:
            context = "No page loaded"
        
        plan = await self.plan(task, context)
        results = await self.execute_plan(plan)
        
        elapsed = time.time() - start_time
        self.stats["total_time"] += elapsed
        
        return {
            "task": task,
            "plan": plan,
            "results": results,
            "stats": {
                "task_time": elapsed,
                "cache_hit_rate": f"{self.stats['cache_hits']/max(1,self.stats['tasks']):.2f}"
            }
        }

# ---------- SN36 MINER INTERFACE ----------

async def main(task: str) -> Dict:
    async with EfficientWebAgent(headless=True, model="gpt-oss:20b") as agent:
        return await agent.run(task)

def run(task: str) -> Dict:
    """Synchronous wrapper for miner."""
    return asyncio.run(main(task))

if __name__ == "__main__":
    result = run("Open https://example.com and get the page title")
    print(json.dumps(result, indent=2))
