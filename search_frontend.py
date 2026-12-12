import os
import csv
import re
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from flask import Flask, request, jsonify
from inverted_index_gcp import *
import gensim.downloader

# Optional embedding models for query expansion
# model_glove = gensim.downloader.load('glove-wiki-gigaword-50')
# model_fasttext = gensim.downloader.load('fasttext-wiki-news-subwords-300')

# Root folder holding indices, posting bins, page rank and page views
DATA_DIR = os.environ.get('DATA_DIR', os.path.expanduser('~'))

# doc_id -> title lookup
doc2title = pd.read_pickle(f'{DATA_DIR}/DocID_Title_Dict/doc2title_dict.pkl')

# Folders that hold the posting list .bin files for each index
base_path = f'{DATA_DIR}/Indices'
title_path_bins = f'{DATA_DIR}/bins/Title_Bins/Title_data/'
body_path_bins = f'{DATA_DIR}/bins/Body_Bins/Body_data/'
anchor_path_bins = f'{DATA_DIR}/bins/Anchor_Bins/Anchor_data/'

# Load the three inverted indices
title_index = InvertedIndex.read_index(base_path, "Title_index")
body_index = InvertedIndex.read_index(base_path, "Body_index")
anchor_index = InvertedIndex.read_index(base_path, "Anchor_index")

# Page views for August 2021
page_views = pd.read_pickle(f'{DATA_DIR}/PageViews/pageviews-202108-user.pkl')

# Page rank scores as doc_id -> score
with open(f'{DATA_DIR}/PageRank/page_rank.csv', 'r') as f:
    pagerank_dict = {int(doc_id): float(score) for doc_id, score in csv.reader(f)}

# Average body length, used by BM25
avgdl = sum(body_index.DL.values()) / body_index.corpus_size


class MyFlaskApp(Flask):
    def run(self, host=None, port=None, debug=None, **options):
        super(MyFlaskApp, self).run(host=host, port=port, debug=debug, **options)


app = MyFlaskApp(__name__)
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

# Each posting is 6 bytes: 4 for doc_id and 2 for tf
TUPLE_SIZE = 6
TF_MASK = 2 ** 16 - 1


# Read the posting list of term w from the bin files in f_name
def read_posting_list(index, w, f_name):
    with closing(MultiFileReader()) as reader:
        locs = [(f_name + lo[0], lo[1]) for lo in index.posting_locs[w]]
        b = reader.read(locs, index.df[w] * TUPLE_SIZE)
        posting_list = []
        for i in range(index.df[w]):
            doc_id = int.from_bytes(b[i * TUPLE_SIZE:i * TUPLE_SIZE + 4], 'big')
            tf = int.from_bytes(b[i * TUPLE_SIZE + 4:(i + 1) * TUPLE_SIZE], 'big')
            posting_list.append((doc_id, tf))
        return posting_list


RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)
all_stopwords = frozenset(stopwords.words('english'))


# Lowercase, split into words and drop stopwords
def tokenize(text):
    return [t.group() for t in RE_WORD.finditer(text.lower()) if t.group() not in all_stopwords]


# Normalized tf-idf for every (doc_id, term) pair in the query terms' posting lists
def get_candidate_documents_and_scores(query_to_search, index, path):
    DL = index.DL
    candidates = {}
    for term in np.unique(query_to_search):
        if term in index.term_total.keys():
            # Cap the posting list length to keep queries fast
            list_of_doc = read_posting_list(index, term, path)[:7100]
            for doc_id, freq in list_of_doc:
                tfidf = (freq / DL[doc_id]) * index.idf_dict[term]
                candidates[(doc_id, term)] = candidates.get((doc_id, term), 0) + tfidf
    return candidates


# Top N (doc_id, score) pairs sorted by score
def get_top_n(sim_dict, N=100):
    return sorted([(doc_id, np.round(score, 5)) for doc_id, score in sim_dict.items()],
                  key=lambda x: x[1], reverse=True)[:N]


# Add words similar to the first 3 query terms using a word embedding model
def expand_query(query_to_search, index, model):
    terms_to_expand = sorted({term: index.term_total[term] for term in query_to_search}.keys())[:3]
    threshold = 0.8
    for term in terms_to_expand:
        query_to_search.extend([word for word, sim in model.most_similar(term) if sim > threshold])
    return query_to_search


# Cosine similarity per doc from the tf-idf candidates
def cosine_similarity(candidates, search_query, index):
    candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    dict_cosine_sim = {}
    for (doc_id, _), tfidf in candidates:
        score = tfidf / (len(search_query) * index.DL.get(doc_id))
        dict_cosine_sim[doc_id] = dict_cosine_sim.get(doc_id, 0) + score
    return dict_cosine_sim


# Count how many distinct query terms appear in each doc
def binary_docs(query_to_search, index, path):
    res = {}
    for term in np.unique(query_to_search):
        for doc_id, tf in read_posting_list(index, term, path):
            res[doc_id] = res.get(doc_id, 0) + 1
    return res


# Sort docs by score and attach their titles
def publish_results(id_score_dict):
    srtd_list = sorted(id_score_dict.items(), key=lambda x: x[1], reverse=True)
    return [(doc_id, doc2title[doc_id]) for doc_id, score in srtd_list if doc_id in doc2title]


# Okapi BM25 ranking over an inverted index
class BM25:
    def __init__(self, index, k1=1.5, b=0.75):
        self.b = b
        self.k1 = k1
        self.doc_len_ = index.DL
        self.df_ = index.df
        self.N_ = index.corpus_size
        self.avgdl_ = avgdl
        self.idf = index.idf_dict

    # BM25 contribution of a single term to a single doc
    def bm25_score(self, tf, term, doc_id):
        B = 1 - self.b + self.b * (self.doc_len_[doc_id] / self.avgdl_)
        return (((self.k1 + 1) * tf) / (B * self.k1 + tf)) * self.idf[term]

    # Sum BM25 scores of all query terms for every doc they appear in
    def search(self, query, index, path):
        res = {}
        for term in query:
            for doc, tf in read_posting_list(index, term, path):
                res[doc] = res.get(doc, 0) + self.bm25_score(tf, term, doc)
        return res


def page_rank_res(doc_lst):
    return [pagerank_dict[doc_id] for doc_id in doc_lst]


def page_view_res(doc_lst):
    return [page_views[doc_id] for doc_id in doc_lst]


# Main search: BM25 plus page rank and views for long queries, title match for short ones
@app.route("/search")
def search():
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    query = tokenize(query)
    if len(query) > 2:
        scores = BM25(body_index).search(query, body_index, body_path_bins)
        for doc_id in list(scores.keys()):
            scores[doc_id] += pagerank_dict.get(doc_id, 0)
            scores[doc_id] += page_views.get(doc_id, 0)
        res = publish_results(scores)[:25]
    else:
        res = publish_results(binary_docs(query, title_index, title_path_bins))[:25]
    return jsonify(res)


# BM25 over article bodies only
@app.route("/search_body")
def search_body():
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    query = tokenize(query)
    # query = expand_query(query, body_index, model_fasttext)
    scores = BM25(body_index).search(query, body_index, body_path_bins)
    res = publish_results(scores)[:25]
    return jsonify(res)


# Binary ranking over article titles
@app.route("/search_title")
def search_title():
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    query = tokenize(query)
    res = publish_results(binary_docs(query, title_index, title_path_bins))
    return jsonify(res)


# Binary ranking over anchor text pointing to each article
@app.route("/search_anchor")
def search_anchor():
    res = []
    query = request.args.get('query', '')
    if len(query) == 0:
        return jsonify(res)
    query = tokenize(query)
    res = publish_results(binary_docs(query, anchor_index, anchor_path_bins))
    return jsonify(res)


# PageRank for a JSON list of wiki ids
@app.route("/get_pagerank", methods=['POST'])
def get_pagerank():
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
        return jsonify([])
    return jsonify(page_rank_res(wiki_ids))


# August 2021 page views for a JSON list of wiki ids
@app.route("/get_pageview", methods=['POST'])
def get_pageview():
    wiki_ids = request.get_json()
    if len(wiki_ids) == 0:
        return jsonify([])
    return jsonify(page_view_res(wiki_ids))


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False)
