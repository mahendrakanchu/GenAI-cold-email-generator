import re

def clean_text(text: str) -> str:
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # Remove script and style content
    text = re.sub(r'<script.*?>.*?</script>', ' ', text, flags=re.DOTALL)
    text = re.sub(r'<style.*?>.*?</style>', ' ', text, flags=re.DOTALL)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()
