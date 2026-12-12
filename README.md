# Wikipedia Search Engine

A search engine over the full English Wikipedia dump, about 6.3 million articles. The indices are built with Spark on a GCP Dataproc cluster and the engine itself is a small Flask app that runs on a Compute Engine VM.

## How it works

Every article is split into three parts, its title, its body text and the anchor text of links pointing to it, and each part gets its own inverted index. Text is lowercased, split into words with a regex and stopwords are removed. For the body it also drops a handful of words that show up on almost every Wikipedia page (category, references, external, links and so on) and any term that appears in 50 documents or fewer, which keeps the body index a manageable size.

Posting lists are packed into 6 bytes per entry (doc id and term frequency), spread across 124 buckets by a hash of the term, and written to binary files in a GCS bucket. The index object itself only keeps the metadata in memory: document frequency, document lengths, total term counts, idf and where each posting list sits on disk.

## Ranking

The main search endpoint looks at the query length. For queries of three or more words it runs BM25 (k1 = 1.5, b = 0.75) over the body index and then adds each page's PageRank and page view count to its score, so well known pages get pushed up. Shorter queries are usually a name or a topic, so for those it just matches against titles, ranking pages by how many query words appear in the title. That turned out to be both faster and more accurate than running BM25 on two word queries.

The other endpoints are there to test each piece on its own. search_body runs BM25 on the body, search_title and search_anchor do the binary match on titles and anchor text, and get_pagerank and get_pageview return the raw scores for a list of article ids.

## Experiments

The first version used tf-idf and cosine similarity on the body and did badly, around 0.04 MAP@40 on the training queries. BM25 alone got to about 0.37. Adding PageRank and page views on top, plus the title search for short queries, brought it to 0.42 with an average response time of about 2.6 seconds.

Query expansion was also tested using GloVe (glove-wiki-gigaword-50) and FastText (fasttext-wiki-news-subwords-300) by adding close neighbours of the query words. It mostly added noise and made queries slower, so it is left out of the final version. The code for it is still in search_frontend.py if you want to try it. Some weighted combinations of title, body and anchor scores did not beat the simpler setup either. The raw logs for every run are in the results folder along with a spreadsheet comparing them.

## Project layout

search_frontend.py is the Flask app with all the search endpoints.

build/index_create.ipynb is the notebook that reads the dump and builds the three indices on Dataproc.

build/inverted_index_gcp.py holds the InvertedIndex class the frontend loads. The title, body and anchor versions are the same code but write their posting files to separate folders in the bucket.

tests/test_engine.py runs the training queries against a live server and prints the time and AP@40 for each one. tests/queries_train.json has those queries with their expected results.

startup_script_gcp.sh installs everything the VM needs.

## Running it

Build the indices with the notebook, then copy the index pickles, the posting bins, the doc id to title map, the PageRank csv and the page views pickle onto the VM. The app looks for them under DATA_DIR, which defaults to your home folder:

    DATA_DIR/Indices
    DATA_DIR/bins/Title_Bins/Title_data
    DATA_DIR/bins/Body_Bins/Body_data
    DATA_DIR/bins/Anchor_Bins/Anchor_data
    DATA_DIR/DocID_Title_Dict/doc2title_dict.pkl
    DATA_DIR/PageRank/page_rank.csv
    DATA_DIR/PageViews/pageviews-202108-user.pkl

Copy build/inverted_index_gcp.py next to search_frontend.py and start the server with

    python3 search_frontend.py

It listens on port 8080. A query looks like http://your-server:8080/search?query=hello+world

To check the scores, point ENGINE_URL at the server and run tests/test_engine.py from inside the tests folder.

Based on the original project by Omer Cohen and Daniella Kapustyan.
