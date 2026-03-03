from bing_image_downloader import downloader

downloader.download(
    "rotten banana",
    limit=150,
    output_dir="dataset",
    adult_filter_off=True,
    force_replace=False,
    timeout=60
)

print("Rotten banana images downloaded.")