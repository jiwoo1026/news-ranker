import os
import json
from typing import List, Dict

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from sqlalchemy import create_engine, text
from dotenv import load_dotenv

from google import genai

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

engine = create_engine(DATABASE_URL, future=True)

app = FastAPI()
templates = Jinja2Templates(directory="templates")


def fetch_10_articles() -> List[Dict]:
    sql = text("""
        SELECT id, title, content
        FROM news_articles
        ORDER BY id ASC
        LIMIT 10
    """)
    with engine.connect() as conn:
        rows = conn.execute(sql).mappings().all()
        return [dict(r) for r in rows]


def build_prompt(articles: List[Dict]) -> str:
    blocks = []
    for a in articles:
        content = (a["content"] or "")[:800]
        blocks.append(f"[{a['id']}] 제목: {a['title']}\n내용: {content}")

    return f"""
너는 뉴스 편집장이다.
아래 10개 기사를 중요도 순으로 1~10위까지 정렬하라.
출력은 반드시 JSON 배열만.
각 원소는 {{ "rank": number, "title": string, "reason": string }} 형식.
기사:
{chr(10).join(blocks)}
""".strip()


def fallback_rank(articles: List[Dict]) -> List[Dict]:
    keywords = {
        "정부": 4, "정책": 4, "법": 4, "규제": 3,
        "금리": 4, "인플레이션": 4, "환율": 3, "증시": 3,
        "전쟁": 5, "안보": 4, "국방": 4,
        "기후": 4, "재난": 5, "폭염": 4, "홍수": 4,
        "ai": 3, "반도체": 4, "배터리": 3, "전기차": 3,
        "의료": 4, "감염": 5, "사고": 5,
        "주거": 4, "청년": 3, "물가": 4
    }

    scored = []
    for a in articles:
        text_all = f"{a['title']} {a['content']}".lower()
        score = 0
        hits = []
        for k, w in keywords.items():
            if k.lower() in text_all:
                score += w
                hits.append(k)

        if hits:
            reason = f"정책/경제/안보/재난/기술 키워드({', '.join(hits[:5])})가 포함되어 파급력이 클 가능성이 높음."
        else:
            reason = "정책/경제/안보/재난/기술 관련 신호가 상대적으로 약해 중요도가 낮게 평가됨."

        scored.append((score, a["title"], reason))

    scored.sort(key=lambda x: x[0], reverse=True)

    return [
        {"rank": i + 1, "title": scored[i][1], "reason": scored[i][2]}
        for i in range(min(10, len(scored)))
    ]


def gemini_rank_or_fallback(prompt: str, articles: List[Dict]) -> List[Dict]:
    try:
        if not GEMINI_API_KEY.strip():
            return fallback_rank(articles)

        client = genai.Client(api_key=GEMINI_API_KEY)
        resp = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
        out = (resp.text or "").strip()

        if out.startswith("```"):
            parts = out.split("```")
            if len(parts) >= 2:
                out = parts[1].strip()
                if out.lower().startswith("json"):
                    out = out[4:].strip()

        data = json.loads(out)
        return sorted(data, key=lambda x: x.get("rank", 999))

    except Exception:
        return fallback_rank(articles)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze")
def analyze():
    articles = fetch_10_articles()
    if len(articles) < 10:
        return JSONResponse({"error": f"DB에 기사 {len(articles)}개만 있음."}, status_code=400)

    prompt = build_prompt(articles)
    ranked = gemini_rank_or_fallback(prompt, articles)
    return {"results": ranked[:10]}