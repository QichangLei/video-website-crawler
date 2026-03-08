#!/usr/bin/env python3
"""
Video Trend Crawler
Fetches trending videos from Bilibili and/or YouTube,
then uses Claude to analyze and summarize current trends.

Usage:
  python crawler.py --platform bilibili
  python crawler.py --platform youtube --region US
  python crawler.py --platform both

Environment variables:
  ANTHROPIC_API_KEY   - Required for Claude analysis
  YOUTUBE_API_KEY     - Required when using YouTube platform
"""

import argparse
import os
import sys
import json
import time
from typing import List, Optional
import requests
import anthropic


# ─── Bilibili ───────────────────────────────────────────────────────────────

BILIBILI_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36",
    "Referer":    "https://www.bilibili.com",
    "Origin":     "https://www.bilibili.com",
}


def fetch_bilibili_trending(limit: int = 30) -> List[dict]:
    """Fetch popular videos from Bilibili popular API."""
    videos = []
    page = 1
    per_page = min(limit, 20)

    while len(videos) < limit:
        url = "https://api.bilibili.com/x/web-interface/popular"
        params = {"ps": per_page, "pn": page}
        resp = requests.get(url, params=params, headers=BILIBILI_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if data.get("code") != 0:
            raise RuntimeError(f"Bilibili API error {data.get('code')}: {data.get('message')}")

        items = data.get("data", {}).get("list", [])
        if not items:
            break

        for item in items:
            stat = item.get("stat", {})
            videos.append({
                "rank":        len(videos) + 1,
                "title":       item.get("title", ""),
                "author":      item.get("owner", {}).get("name", ""),
                "description": item.get("desc", ""),
                "tags":        item.get("tname", ""),
                "views":       stat.get("view", 0),
                "likes":       stat.get("like", 0),
                "coins":       stat.get("coin", 0),
                "shares":      stat.get("share", 0),
                "comments":    stat.get("reply", 0),
                "danmaku":     stat.get("danmaku", 0),
            })
            if len(videos) >= limit:
                break

        if not data.get("data", {}).get("no_more"):
            page += 1
        else:
            break

    return videos


def fetch_bilibili_hot_search() -> List[str]:
    """Fetch Bilibili hot search keywords."""
    url = "https://s.search.bilibili.com/main/hotword"
    try:
        resp = requests.get(url, headers=BILIBILI_HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        return [item["keyword"] for item in data.get("list", [])[:20]]
    except Exception:
        return []


# ─── YouTube ────────────────────────────────────────────────────────────────

def fetch_youtube_trending(api_key: str, region: str = "US", limit: int = 30) -> List[dict]:
    """Fetch trending videos from YouTube Data API v3."""
    url = "https://www.googleapis.com/youtube/v3/videos"
    params = {
        "part":           "snippet,statistics",
        "chart":          "mostPopular",
        "regionCode":     region,
        "maxResults":     min(limit, 50),
        "key":            api_key,
    }

    resp = requests.get(url, params=params, timeout=15)
    if resp.status_code == 403:
        raise RuntimeError("YouTube API key is invalid or quota exceeded.")
    resp.raise_for_status()
    data = resp.json()

    videos = []
    for i, item in enumerate(data.get("items", []), 1):
        snippet = item.get("snippet", {})
        stats   = item.get("statistics", {})
        videos.append({
            "rank":        i,
            "title":       snippet.get("title", ""),
            "author":      snippet.get("channelTitle", ""),
            "description": snippet.get("description", "")[:300],
            "tags":        ", ".join(snippet.get("tags", [])[:10]),
            "category":    snippet.get("categoryId", ""),
            "views":       int(stats.get("viewCount", 0)),
            "likes":       int(stats.get("likeCount", 0)),
            "comments":    int(stats.get("commentCount", 0)),
        })

    return videos


# ─── Claude analysis ────────────────────────────────────────────────────────

def build_prompt(platform: str, videos: List[dict], hot_keywords: Optional[List[str]] = None) -> str:
    """Build the analysis prompt from video data."""
    lines = [f"## {platform} Trending Videos ({len(videos)} videos)\n"]

    for v in videos:
        views_fmt = f"{v['views']:,}" if v.get("views") else "N/A"
        likes_fmt = f"{v['likes']:,}" if v.get("likes") else "N/A"
        lines.append(
            f"Rank {v['rank']}: \"{v['title']}\"\n"
            f"  Creator: {v['author']} | Category/Tags: {v.get('tags', 'N/A')}\n"
            f"  Views: {views_fmt} | Likes: {likes_fmt}"
            + (f" | Comments: {v['comments']:,}" if v.get('comments') else "")
            + "\n"
            + (f"  Description: {v['description'][:150]}\n" if v.get('description') else "")
        )

    if hot_keywords:
        lines.append(f"\n## Hot Search Keywords\n{', '.join(hot_keywords)}")

    video_data = "\n".join(lines)

    return f"""You are a trend analyst. Based on the following trending video data from {platform}, provide a concise trend report.

{video_data}

Please analyze and produce a structured report covering:

1. **Top Themes & Topics** - What subjects/topics dominate the trending list?
2. **Popular Content Formats** - What types of videos are trending (tutorials, vlogs, news, entertainment, etc.)?
3. **Notable Creators/Channels** - Any creators appearing multiple times or with outsized engagement?
4. **Engagement Patterns** - Which videos have unusually high likes, comments, or shares relative to views?
5. **Current Hot Topics** - What events, trends, or cultural moments are driving views right now?
6. **Summary** - One paragraph summarizing what people are most interested in today.

Be specific and cite actual video titles from the data. Keep the report concise and actionable."""


def analyze_with_claude(prompt: str) -> str:
    """Send prompt to Claude and stream the response."""
    client = anthropic.Anthropic()

    print("\n--- Claude Trend Analysis ---\n")

    result = []
    with client.messages.stream(
        model="claude-sonnet-4-6",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
            result.append(text)

    print("\n")
    return "".join(result)


# ─── Output helpers ──────────────────────────────────────────────────────────

def save_report(platform: str, videos: list[dict], analysis: str, output_dir: str = "."):
    """Save raw data and analysis report to files."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = f"{output_dir}/{platform.lower()}_{timestamp}"

    with open(f"{prefix}_raw.json", "w", encoding="utf-8") as f:
        json.dump(videos, f, ensure_ascii=False, indent=2)

    with open(f"{prefix}_report.txt", "w", encoding="utf-8") as f:
        f.write(f"{platform} Trend Report — {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        f.write(analysis)

    print(f"Saved: {prefix}_raw.json")
    print(f"Saved: {prefix}_report.txt")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Video trend crawler with Claude analysis")
    parser.add_argument(
        "--platform", choices=["bilibili", "youtube", "both"], default="bilibili",
        help="Platform to crawl (default: bilibili)"
    )
    parser.add_argument(
        "--region", default="US",
        help="YouTube region code, e.g. US, TW, JP (default: US)"
    )
    parser.add_argument(
        "--limit", type=int, default=30,
        help="Number of trending videos to fetch (default: 30)"
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save raw data and report to files"
    )
    parser.add_argument(
        "--output-dir", default=".",
        help="Directory to save output files (default: current directory)"
    )
    parser.add_argument(
        "--no-analysis", action="store_true",
        help="Skip Claude analysis, only print raw video list"
    )
    args = parser.parse_args()

    # Check API keys
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if not args.no_analysis and not anthropic_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.")
        print("Set it with: export ANTHROPIC_API_KEY=your_key_here")
        print("Or use --no-analysis to skip Claude analysis.")
        sys.exit(1)

    youtube_key = os.environ.get("YOUTUBE_API_KEY")
    if args.platform in ("youtube", "both") and not youtube_key:
        print("Error: YOUTUBE_API_KEY environment variable is not set.")
        print("Get a key at: https://console.cloud.google.com/")
        print("Set it with: export YOUTUBE_API_KEY=your_key_here")
        sys.exit(1)

    platforms_to_run = ["bilibili", "youtube"] if args.platform == "both" else [args.platform]

    for platform in platforms_to_run:
        print(f"\n{'='*60}")
        print(f"Fetching {platform.upper()} trending videos...")
        print(f"{'='*60}")

        try:
            if platform == "bilibili":
                videos = fetch_bilibili_trending(limit=args.limit)
                hot_keywords = fetch_bilibili_hot_search()
                if hot_keywords:
                    print(f"Hot keywords: {', '.join(hot_keywords[:10])}")
            else:
                videos = fetch_youtube_trending(youtube_key, region=args.region, limit=args.limit)
                hot_keywords = None

        except Exception as e:
            print(f"Failed to fetch {platform} data: {e}")
            continue

        # Print basic list
        print(f"\nTop {len(videos)} trending videos:")
        for v in videos[:10]:
            views = f"{v['views']:,}" if v.get("views") else "N/A"
            print(f"  #{v['rank']:2d} [{views:>12} views] {v['title'][:60]}")
        if len(videos) > 10:
            print(f"  ... and {len(videos) - 10} more")

        if args.no_analysis:
            if args.save:
                os.makedirs(args.output_dir, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                path = f"{args.output_dir}/{platform}_{ts}_raw.json"
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(videos, f, ensure_ascii=False, indent=2)
                print(f"Saved: {path}")
            continue

        # Analyze with Claude
        prompt = build_prompt(platform.capitalize(), videos, hot_keywords)
        analysis = analyze_with_claude(prompt)

        if args.save:
            os.makedirs(args.output_dir, exist_ok=True)
            save_report(platform, videos, analysis, args.output_dir)


if __name__ == "__main__":
    main()
