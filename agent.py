import asyncio
from playwright.async_api import async_playwright

async def main(task: str):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        await page.goto("https://example.com")
        content = await page.content()
        await browser.close()
        return {"result": "success", "content": content[:100]}

def run(task: str):
    return asyncio.run(main(task))
