from duckduckgo_search import DDGS

def web_search(query: str, max_results: int = 3):
    with DDGS() as ddgs:
        results = [r for r in ddgs.text(query, max_results=max_results)]
    return [f"{r['title']}: {r['body']} ({r['href']})" for r in results]
