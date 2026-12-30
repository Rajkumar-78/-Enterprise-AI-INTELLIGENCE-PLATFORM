# Exported from enterprise_ai_capstone.ipynb

from app.analytics import make_eda
merged = make_eda()
merged.head()

from app.ml import train
metrics = train()
metrics

from app.rag import chunks, retrieve
len(chunks()), retrieve('What is the domestic travel booking policy?', top_k=3)

from app.advanced_nlp import train_word2vec, train_pytorch_classifier
# Optional: uncomment after installing optional dependencies and reviewing dataset size.
# train_word2vec()
# train_pytorch_classifier()

