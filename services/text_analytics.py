import base64
from collections import Counter
from io import BytesIO
from typing import Any, Dict

import matplotlib.pyplot as plt
from wordcloud import WordCloud


class TextAnalytics:
    @staticmethod
    def get_top_words(text: str, top_n: int = 10) -> Dict[str, int]:
        words = text.lower().split()
        common = Counter(words).most_common(top_n)
        return dict(common)

    @staticmethod
    def generate_wordcloud(text: str) -> str:
        wc = WordCloud(width=800, height=400, background_color="white").generate(text)
        buffer = BytesIO()
        wc.to_image().save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @staticmethod
    def generate_bar_chart(word_freq_dict: Dict[str, int]) -> str:
        fig, ax = plt.subplots(figsize=(10, 5))
        words, freqs = zip(*word_freq_dict.items())
        ax.bar(words, freqs, color="skyblue")
        ax.set_title("Top Words Frequency")
        ax.set_ylabel("Count")
        plt.xticks(rotation=45)
        buffer = BytesIO()
        fig.savefig(buffer, format="PNG", bbox_inches="tight")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
