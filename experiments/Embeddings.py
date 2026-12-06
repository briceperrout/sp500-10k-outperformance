from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from Dataset import load_dataset, X_train_text, y_train, X_test_text, y_test, make_label
import pandas as pd
from datetime import datetime



model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

emb_train = model.encode(X_train_text, batch_size=16, show_progress_bar=True)
emb_test  = model.encode(X_test_text, batch_size=16, show_progress_bar=True)

clf = LogisticRegression(max_iter=1000)
clf.fit(emb_train, y_train)

y_proba = clf.predict_proba(emb_test)[:, 1]
y_pred  = clf.predict(emb_test)

print("AUC :", roc_auc_score(y_test, y_proba))
print(classification_report(y_test, y_pred))