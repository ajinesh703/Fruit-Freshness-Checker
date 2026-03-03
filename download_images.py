from icrawler.builtin import BingImageCrawler
import os

# Yahan apni classes likho
search_queries = [
    "fresh apple",
    "rotten apple",
    "fresh banana",
    "rotten banana",
    "fresh tomato",
    "rotten tomato"
]

# Main dataset folder
base_dir = "dataset"

for query in search_queries:
    folder_name = query.replace(" ", "_")
    save_path = os.path.join(base_dir, folder_name)

    os.makedirs(save_path, exist_ok=True)

    crawler = BingImageCrawler(storage={'root_dir': save_path})
    crawler.crawl(keyword=query, max_num=200)

print("Download Complete")