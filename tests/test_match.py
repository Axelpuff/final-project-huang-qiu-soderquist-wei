"""Offline tests for span detection, using an in-memory corpus and a whitespace
tokenizer (no network, no model)."""
import random

from phase1.match import classify, find_spans, longest_common_substring, annotate_prompt_overlap


class WsTok:
    """Whitespace tokenizer with the HF fast-tokenizer call signature."""

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True):
        ids, offs, i = [], [], 0
        for w in text.split(" "):
            if w:
                ids.append(self.vocab.setdefault(w, len(self.vocab)))
                offs.append((i, i + len(w)))
            i += len(w) + 1
        return {"input_ids": ids, "offset_mapping": offs}


class FakeCorpus:
    def __init__(self, docs, tok):
        self.docs = [tok(d)["input_ids"] for d in docs]
        self.n_queries = 0

    def count(self, ids):
        self.n_queries += 1
        n, c = len(ids), 0
        for d in self.docs:
            c += sum(1 for i in range(len(d) - n + 1) if d[i:i + n] == ids)
        return c

    def suffix_len(self, ids):
        self.n_queries += 1
        for k in range(len(ids), 0, -1):
            if self._has(ids[-k:]):
                return k
        return 0

    def _has(self, ids):
        n = len(ids)
        return any(d[i:i + n] == ids for d in self.docs for i in range(len(d) - n + 1))


def words(rng, n, prefix):
    return " ".join(f"{prefix}{rng.randrange(10**6)}" for _ in range(n))


def test_finds_planted_spans_exactly():
    rng = random.Random(0)
    tok = WsTok()
    for trial in range(30):
        doc1, doc2 = words(rng, 80, "a"), words(rng, 80, "b")
        n1, n2 = rng.randrange(13, 60), rng.randrange(13, 60)
        o1, o2 = rng.randrange(0, 80 - n1), rng.randrange(0, 80 - n2)
        s1 = " ".join(doc1.split()[o1:o1 + n1])
        s2 = " ".join(doc2.split()[o2:o2 + n2])
        text = " ".join([words(rng, rng.randrange(0, 20), "x"), s1,
                         words(rng, rng.randrange(1, 20), "y"), s2,
                         words(rng, rng.randrange(0, 20), "z")]).strip()
        corpus = FakeCorpus([doc1, doc2], tok)
        spans = find_spans(text, corpus, tok, stride=6, tau=8)
        assert [s.text for s in spans] == [s1, s2], trial
        for s in spans:
            assert text[s.char_start:s.char_end] == s.text
            assert s.count == 1 and s.n_tokens == len(s.text.split())


def test_recall_threshold_and_query_budget():
    rng = random.Random(1)
    tok = WsTok()
    doc = words(rng, 200, "a")
    planted = " ".join(doc.split()[50:63])          # 13 tokens = tau + stride - 1
    text = words(rng, 301, "x") + " " + planted + " " + words(rng, 290, "y")
    corpus = FakeCorpus([doc], tok)
    spans = find_spans(text, corpus, tok, stride=6, tau=8)
    assert [s.text for s in spans] == [planted]
    assert corpus.n_queries < 604 / 6 + 25          # ~n/stride + a few per span


def test_whole_text_is_one_span_and_no_false_positives():
    rng = random.Random(2)
    tok = WsTok()
    doc = words(rng, 120, "a")
    assert [s.text for s in find_spans(doc, FakeCorpus([doc], tok), tok)] == [doc]
    assert find_spans(words(rng, 120, "q"), FakeCorpus([doc], tok), tok) == []


def test_overlapping_spans_from_two_documents():
    rng = random.Random(3)
    tok = WsTok()
    shared = words(rng, 10, "s").split()
    d1 = words(rng, 30, "a").split() + shared
    d2 = shared + words(rng, 30, "b").split()
    text = " ".join(d1 + d2[len(shared):])          # d1 then d2, overlapping on `shared`
    spans = find_spans(text, FakeCorpus([" ".join(d1), " ".join(d2)], tok), tok)
    assert [s.text for s in spans] == [" ".join(d1), " ".join(d2)]


def test_filters():
    assert longest_common_substring("hello brave new world", "a brave new day") == len(" brave new ")
    base = {"n_chars": 120, "prompt_lcs": 0, "count": 3}
    assert classify(base, l_chars=50, f_max=1000) == "event"
    assert classify({**base, "n_chars": 40}, l_chars=50, f_max=1000) == "short"
    assert classify({**base, "prompt_lcs": 90}, l_chars=50, f_max=1000) == "prompt_copy"
    assert classify({**base, "count": 5000}, l_chars=50, f_max=1000) == "boilerplate"
    rng = random.Random(4)
    tok = WsTok()
    doc = words(rng, 40, "a")
    spans = find_spans(doc, FakeCorpus([doc], tok), tok)
    annotate_prompt_overlap(spans, "Please continue: " + doc[:100])
    assert spans[0].prompt_lcs == 100
