import requests
import csv
import time
import re
import os

# ======= Configuration =======
API_KEY = os.getenv("YOUTUBE_API_KEY", "")
# REGION_CODE = os.getenv("YOUTUBE_REGION_CODE", "US")
CATEGORY_IDS = ["19", "17", "26"]  # Three categories
VIDEOS_PER_CATEGORY = 200  # Number of videos per category
OUTPUT_FILE = os.getenv("YOUTUBE_OUTPUT_FILE", "./youtube_videos_suspect_add_2.csv")

# Category mapping
CATEGORY_MAP = {
    "19": "Travel & Events",
    "17": "Sports",
    "26": "Howto & Style",
}

# Time range (UTC, must be ISO 8601)
PUBLISHED_AFTER = "2021-06-01T00:00:00Z"
PUBLISHED_BEFORE = "2023-05-30T23:59:59Z"


# ======= Convert ISO 8601 duration to MM:SS =======
def iso8601_to_mmss(duration):
    pattern = re.compile(r'PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?')
    match = pattern.match(duration)
    if not match:
        return ""
    hours, minutes, seconds = match.groups()
    total_seconds = int(hours or 0) * 3600 + int(minutes or 0) * 60 + int(seconds or 0)
    mm = total_seconds // 60
    ss = total_seconds % 60
    return f"{mm}:{ss:02d}"


# ======= Fetch search results (supports pagination and de-duplication) =======
def search_videos(category_id, max_results):
    search_url = "https://www.googleapis.com/youtube/v3/search"
    videos = []
    seen = set()  # De-duplication across pages
    next_page_token = None

    while len(videos) < max_results:
        params = {
            "part": "snippet",
            "type": "video",
            "videoCategoryId": category_id,
            # "regionCode": REGION_CODE,
            "maxResults": min(50, max_results - len(videos)),
            "order": "viewCount",
            "publishedAfter": PUBLISHED_AFTER,
            "publishedBefore": PUBLISHED_BEFORE,
            "key": API_KEY,
            "pageToken": next_page_token
        }
        response = requests.get(search_url, params=params)
        data = response.json()
        if "items" not in data:
            print(f"[ERROR] Request failed for category {category_id}: {data}")
            break

        for item in data["items"]:
            vid = item["id"]["videoId"]
            if vid not in seen:
                videos.append(vid)
                seen.add(vid)

        next_page_token = data.get("nextPageToken")
        if not next_page_token:
            break
        time.sleep(0.1)

    return videos[:max_results]


# ======= Fetch video details =======
def get_video_details(video_ids, category_id):
    video_url = "https://www.googleapis.com/youtube/v3/videos"
    results = []

    for i in range(0, len(video_ids), 50):
        params = {
            "part": "snippet,statistics,contentDetails",
            "id": ",".join(video_ids[i:i+50]),
            "key": API_KEY
        }

        response = requests.get(video_url, params=params)
        data = response.json()

        if "items" not in data:
            continue

        for item in data["items"]:
            snippet = item["snippet"]
            stats = item.get("statistics", {})
            details = item.get("contentDetails", {})
            duration_iso = details.get("duration", "")
            results.append({
                "videoId": item["id"],
                "title": snippet.get("title"),
                "channel": snippet.get("channelTitle"),
                "publishedAt": snippet.get("publishedAt"),
                "views": stats.get("viewCount", "0"),
                "likes": stats.get("likeCount", "0"),
                "comments": stats.get("commentCount", "0"),
                "categoryId": category_id,
                "categoryName": CATEGORY_MAP.get(category_id, "Unknown"),
                # "regionCode": REGION_CODE,
                "duration": iso8601_to_mmss(duration_iso),
                "url": f"https://www.youtube.com/watch?v={item['id']}"
            })

        time.sleep(0.1)

    return results


# ======= Export CSV =======
def save_to_csv(videos):
    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "videoId", "title", "channel", "publishedAt",
                "views", "likes", "comments",
                "categoryId", "categoryName", "regionCode", "duration", "url"
            ]
        )
        writer.writeheader()
        writer.writerows(videos)
    print(f"[DONE] Exported {len(videos)} records to {OUTPUT_FILE}")


# ======= Main program =======
if __name__ == "__main__":
    if not API_KEY:
        raise ValueError("YOUTUBE_API_KEY is empty. Set it in your environment before running.")

    all_videos = []
    for category_id in CATEGORY_IDS:
        print(
            f"[INFO] Fetching top {VIDEOS_PER_CATEGORY} popular videos for "
            f"category {category_id} ({CATEGORY_MAP.get(category_id)})..."
        )
        video_ids = search_videos(category_id, VIDEOS_PER_CATEGORY)
        if not video_ids:
            print(f"[WARN] No videos were fetched for category {category_id}")
            continue
        videos = get_video_details(video_ids, category_id)
        all_videos.extend(videos)

    save_to_csv(all_videos)
