from icrawler.builtin import BingImageCrawler

classes = [
    "person",
    "car",
    "motorbike",
    "chair",
    "stairs",
    "door",
    "bicycle"
]

for c in classes:
    print(f"Downloading images for: {c}")

    crawler = BingImageCrawler(
        storage={'root_dir': f'dataset/{c}'}
    )

    crawler.crawl(
        keyword=c,
        max_num=300
    )