import itertools
import pickle
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from google.cloud import storage

# Max size of a single posting .bin file
BLOCK_SIZE = 1999998

# Folder in the bucket where this index's posting files go
GCS_PREFIX = "postings_gcp"


# Writes bytes across numbered .bin files and uploads each full file to GCS
class MultiFileWriter:
    def __init__(self, base_dir, name, bucket_name):
        self._base_dir = Path(base_dir)
        self._name = name
        self._file_gen = (open(self._base_dir / f'{name}_{i:03}.bin', 'wb')
                          for i in itertools.count())
        self._f = next(self._file_gen)
        self.client = storage.Client()
        self.bucket = self.client.bucket(bucket_name)

    # Write b and return the (file_name, offset) chunks it landed in
    def write(self, b):
        locs = []
        while len(b) > 0:
            pos = self._f.tell()
            remaining = BLOCK_SIZE - pos
            # Current file is full, upload it and roll over to the next one
            if remaining == 0:
                self._f.close()
                self.upload_to_gcp()
                self._f = next(self._file_gen)
                pos, remaining = 0, BLOCK_SIZE
            self._f.write(b[:remaining])
            locs.append((self._f.name, pos))
            b = b[remaining:]
        return locs

    def close(self):
        self._f.close()

    def upload_to_gcp(self):
        file_name = self._f.name
        self.bucket.blob(f"{GCS_PREFIX}/{file_name}").upload_from_filename(file_name)


# Reads bytes back from the (file_name, offset) chunks
class MultiFileReader:
    def __init__(self):
        self._open_files = {}

    def read(self, locs, n_bytes):
        b = []
        for f_name, offset in locs:
            if f_name not in self._open_files:
                self._open_files[f_name] = open(f_name, 'rb')
            f = self._open_files[f_name]
            f.seek(offset)
            n_read = min(n_bytes, BLOCK_SIZE - offset)
            b.append(f.read(n_read))
            n_bytes -= n_read
        return b''.join(b)

    def close(self):
        for f in self._open_files.values():
            f.close()

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


# Each posting is 6 bytes: 4 for doc_id and 2 for tf
TUPLE_SIZE = 6
TF_MASK = 2 ** 16 - 1


class InvertedIndex:
    def __init__(self, docs={}):
        self.df = Counter()                       # term -> number of docs containing it
        self.term_total = Counter()               # term -> total count in the corpus
        self._posting_list = defaultdict(list)    # in-memory postings, only used while building
        self.posting_locs = defaultdict(list)     # term -> [(bin file, offset)] on disk
        self.DL = {}                              # doc_id -> doc length
        self.idf_dict = {}                        # term -> idf
        self.avg_DL = 0                           # average doc length, for BM25
        self.corpus_size = 0                      # number of docs
        for doc_id, tokens in docs.items():
            self.add_doc(doc_id, tokens)

    # Count term frequencies of a doc and add them to the in-memory index
    def add_doc(self, doc_id, tokens):
        w2cnt = Counter(tokens)
        for w, cnt in w2cnt.items():
            self.df[w] = self.df.get(w, 0) + 1
            self._posting_list[w].append((doc_id, cnt))

    # Save the index metadata (not the postings) as name.pkl
    def write_index(self, base_dir, name):
        self._write_globals(base_dir, name)

    def _write_globals(self, base_dir, name):
        with open(Path(base_dir) / f'{name}.pkl', 'wb') as f:
            pickle.dump(self, f)

    # Leave the in-memory postings out of the pickle
    def __getstate__(self):
        state = self.__dict__.copy()
        del state['_posting_list']
        return state

    # Yield (term, [(doc_id, tf), ...]) for every term in the index
    def posting_lists_iter(self):
        with closing(MultiFileReader()) as reader:
            for w, locs in self.posting_locs.items():
                b = reader.read(locs[0], self.df[w] * TUPLE_SIZE)
                posting_list = []
                for i in range(self.df[w]):
                    doc_id = int.from_bytes(b[i * TUPLE_SIZE:i * TUPLE_SIZE + 4], 'big')
                    tf = int.from_bytes(b[i * TUPLE_SIZE + 4:(i + 1) * TUPLE_SIZE], 'big')
                    posting_list.append((doc_id, tf))
                yield w, posting_list

    @staticmethod
    def read_index(base_dir, name):
        with open(Path(base_dir) / f'{name}.pkl', 'rb') as f:
            return pickle.load(f)

    @staticmethod
    def delete_index(base_dir, name):
        (Path(base_dir) / f'{name}.pkl').unlink()
        for p in Path(base_dir).rglob(f'{name}_*.bin'):
            p.unlink()

    # Write one bucket of (term, postings) to disk and GCS, used by Spark workers
    @staticmethod
    def write_a_posting_list(b_w_pl, bucket_name):
        posting_locs = defaultdict(list)
        bucket_id, list_w_pl = b_w_pl
        with closing(MultiFileWriter(".", bucket_id, bucket_name)) as writer:
            for w, pl in list_w_pl:
                # Pack each (doc_id, tf) into 6 bytes
                b = b''.join([(doc_id << 16 | (tf & TF_MASK)).to_bytes(TUPLE_SIZE, 'big') for doc_id, tf in pl])
                posting_locs[w].extend(writer.write(b))
            writer.upload_to_gcp()
            InvertedIndex._upload_posting_locs(bucket_id, posting_locs, bucket_name)
        return bucket_id

    # Save this bucket's term -> locations map and upload it
    @staticmethod
    def _upload_posting_locs(bucket_id, posting_locs, bucket_name):
        with open(f"{bucket_id}_posting_locs.pickle", "wb") as f:
            pickle.dump(posting_locs, f)
        bucket = storage.Client().bucket(bucket_name)
        bucket.blob(f"{GCS_PREFIX}/{bucket_id}_posting_locs.pickle").upload_from_filename(f"{bucket_id}_posting_locs.pickle")

    # Read the posting list of term w from the bin files in f_name
    def read_posting_list(self, w, f_name):
        with closing(MultiFileReader()) as reader:
            locs = [(f_name + lo[0], lo[1]) for lo in self.posting_locs[w]]
            b = reader.read(locs, self.df[w] * TUPLE_SIZE)
            posting_list = []
            for i in range(self.df[w]):
                doc_id = int.from_bytes(b[i * TUPLE_SIZE:i * TUPLE_SIZE + 4], 'big')
                tf = int.from_bytes(b[i * TUPLE_SIZE + 4:(i + 1) * TUPLE_SIZE], 'big')
                posting_list.append((doc_id, tf))
            return posting_list
