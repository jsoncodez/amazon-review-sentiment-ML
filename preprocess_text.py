#preprocess.py
#helper function to preprocess dataset, standardizing text font and styling and removing punctuation


import re


def preprocess(text):

    """
    #MANUAL TEXT PROCESSING

    sep_words = text.split()

    mod_text = ' '.join(sep_words)

    # REMOVING LEADING/TRAILLING WHITESPACE
    mod_text = mod_text.strip()
    """
    contractions = {
        "i'm": "i am",
        "you're": "you are",
        "he's": "he is",
        "she's": "she is",
        "it's": "it is",
        "we're": "we are",
        "they're": "they are",
        "i've": "i have",
        "you've": "you have",
        "we've": "we have",
        "they've": "they have",
        "i'd": "i would",
        "you'll": "you will",
        "we'll": "we will",
        "they'll": "they will",
        "i'll": "i will",

        "can't": "cannot",
        "don't": "do not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "won't": "will not",
        "hasn't": "has not",
        "haven't": "have not",
        "hadn't": "had not",
        "shouldn't": "should not",
        "wouldn't": "would not",
        "couldn't": "could not",
        "mightn't": "might not",
        "mustn't": "must not",
        "needn't": "need not",
        "oughtn't": "ought not",
        "would've": "would have",
        "could've": "could have",
        "should've": "should have",

        "what's": "what is",
        "who's": "who is",
        "where's": "where is",
        "when's": "when is",
        "why's": "why is",
        "how's": "how is",
        "that's": "that is",
        "this's": "this is",

        "let's": "let us",
        "here's": "here is",
        "there's": "there is",
        "who've": "who have",
        "i'll": "i will",
        "we'll": "we will",
        "you'll": "you will"
    }


    text = str(text).lower()
    # text = text.lower()

    #ITERATE THROUGH TO EXPAND CONTRACTIONS i.e. don't => do not
    ## need to add ability to detect misspelled words that still would be considered contraction
    for contraction, expansion in contractions.items():
        text = re.sub(r'\b' + contraction + r'\b', expansion, text)

    #IMPORTED re for regex - syntax: re.sub(pattern, replace, string, count = 0, flags=0)

    text = re.sub(r'[^\w\s]', '', text)                        # punctuation, white spaces



    text = re.sub(r'\d+', '', text)  # multiple numbers
    text = re.sub(r'\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}', '', text)  # remove dates
    text = re.sub(r'<.*?>', '', text)
    #
    # emoji_pattern = re.compile("[\U0001F600-\U0001F64F\u2600-\u26FF\u2700-\u27BF\u2B50\u231A\uFE0F]+", flags=re.UNICODE)#remove html tags
    #
    # text = re.sub(emoji_pattern, '', text)                                 # remove emojis
    text = re.sub(r'\s+', ' ', text).strip()                        # multiple spaces between words
    text = re.sub(r'^\s+|\s+$', '', text)                           #lead/trail whitespace
    text = re.sub(r'^\s+', '', text)
    text = text.strip()#lead/trail whitespace

    return text