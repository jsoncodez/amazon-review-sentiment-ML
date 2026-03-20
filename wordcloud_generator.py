#worldcloud_generator.py

import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
from wordcloud import WordCloud, STOPWORDS, ImageColorGenerator


all_stopwords = set(STOPWORDS)
all_stopwords.update('english')
custom_stopwords = ['why','doesn', 'hasn', 'haven', 'let', 'll', 'mustn', 're', 'shan', 've', 'weren', 'why', 'amazon',
                    'prime', 'seller', 'account', 'phone', 'day', 'product', 'i', 'today', 'package', 'item', 'delivery',
                    'shopping']

keep_words = {'not', 'no', 'nor', 'but', 'however', 'very', 'more', 'most', 'wasn', "wasn't", 'shouldn',
              "shouldn't", 'won', "won't", 'wouldn', "wouldn't", 'isn', "isn't", 'can', "can't", 'doesn',
              'don', "don't", 'hadn', "hadn't", 'couldn', "couldn't", "again", "against", "aren't", "because",
              "cannot", "does", "didn't", "doing","down", "off", "i'd", "yourself","why", "would", "should",
              "ever", "i'd", "like",}

all_stopwords.update(custom_stopwords)
all_stopwords = all_stopwords - keep_words
all_stopwords = list(all_stopwords)
all_stopwords.sort()


def generate_wordcloud(joined_reviews):
    wordcloud = WordCloud(width=1600,
                          height=800,
                          stopwords=all_stopwords,
                          background_color='gray',
                          max_words=1000).generate(joined_reviews)

    plt.figure(figsize=(15, 10))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')  # Don't show the axes for the word cloud
    plt.show()

    return all_stopwords
