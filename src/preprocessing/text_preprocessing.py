"""Normalization steps and measurement helpers for the text preprocessing chapter.

Every normalization step is a pure ``str -> str`` function with no fitted state,
so applying it before cross-validation cannot leak information between folds.
"""

import html
import re
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from html.parser import HTMLParser

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin

from preprocessing import RANDOM_STATE

# AG News lost the "&" of many entities and left a space in its place
# ("Haiti #39;s", "AT amp;T"). The optional space is consumed so the repaired
# entity rejoins its neighbor. The second look-behind skips words that merely
# end in an entity name, such as "slamp;", and the "lt;" inside "&amp;lt;".
_BROKEN_ENTITY = re.compile(r"(?<!&) ?(?<![\w&;])(quot|lt|gt|amp|#\d+|#[xX][0-9A-Fa-f]+);")
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION = re.compile(r"(?<![\w.])@\w+")
_HASHTAG = re.compile(r"(?<![\w&])#([^\W\d_]\w*)")
_SYMBOL = re.compile(r"[^\w'’-]|_")
# Apostrophes and hyphens survive only between two letters or digits.
_LOOSE_MARK = re.compile(r"(?<![^\W_])['’-]|['’-](?![^\W_])")
_NUMBER_TOKEN = re.compile(r"(?<!\S)[\d'’-]+(?!\S)")
# "(Reuters)" tags and "Reuters - " datelines; "Reuters-owned" is left alone.
_WIRE_TAG = re.compile(r"\((?:Reuters|AP|AFP)\)|(?<![\w-])(?:Reuters|AP|AFP)\s+-(?=\s)")


def repair_entities(text: str) -> str:
    """Restore entities that lost their ampersand, then decode all HTML entities.

    ``#39;``, ``#36;``, and bare ``quot;``, ``lt;``, ``gt;``, ``amp;`` regain
    their ``&`` (absorbing the single space that replaced it). Decoding repeats
    until the text stops changing, so double escapes such as ``&amp;lt;`` become
    ``<``. Escaped markup therefore turns into real tags for :func:`strip_html`.
    """
    text = _BROKEN_ENTITY.sub(r"&\1;", text)
    while (decoded := html.unescape(text)) != text:
        text = decoded
    return text


class _TextExtractor(HTMLParser):
    """Collect the text content of an HTML fragment, one piece per text node.

    Adjacent character data between two markup events is merged into one
    piece, CDATA sections count as text, and the contents of ``script``,
    ``style``, and ``template`` elements are skipped.
    """

    _SKIPPED = frozenset({"script", "style", "template"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pieces: list[str] = []
        self._buffer: list[str] = []
        self._skip_depth = 0

    def flush(self) -> None:
        if self._buffer:
            self.pieces.append("".join(self._buffer))
            self._buffer = []

    def handle_starttag(self, tag, attrs) -> None:
        self.flush()
        if tag in self._SKIPPED:
            self._skip_depth += 1

    def handle_startendtag(self, tag, attrs) -> None:
        self.flush()

    def handle_endtag(self, tag) -> None:
        self.flush()
        if tag in self._SKIPPED and self._skip_depth:
            self._skip_depth -= 1

    def handle_comment(self, data) -> None:
        self.flush()

    def handle_decl(self, decl) -> None:
        self.flush()

    def handle_pi(self, data) -> None:
        self.flush()

    def unknown_decl(self, data) -> None:
        self.flush()
        if data.startswith("CDATA[") and not self._skip_depth:
            self.pieces.append(data[len("CDATA[") :])

    def handle_data(self, data) -> None:
        if not self._skip_depth:
            self._buffer.append(data)


def strip_html(text: str) -> str:
    """Remove HTML tags and keep their text content, joined by single spaces.

    Uses the standard library's ``html.parser``: every text node becomes one
    piece and the pieces are joined with a space, so ``x <b>bold</b> y``
    becomes ``x  bold  y``. Comments, declarations, and the contents of
    ``script``, ``style``, and ``template`` elements are dropped. A ``<`` that
    does not open a tag stays as text. Text without ``<`` is returned unchanged,
    which also keeps a literal comparison such as ``profit < forecast`` intact.
    """
    if "<" not in text:
        return text
    parser = _TextExtractor()
    parser.feed(text)
    parser.close()
    parser.flush()
    return " ".join(parser.pieces)


def replace_backslashes(text: str) -> str:
    """Replace literal backslashes, which stand for lost line breaks, with spaces."""
    return text.replace("\\", " ")


def remove_urls(text: str) -> str:
    """Delete ``http(s)://`` and ``www.`` addresses up to the next whitespace."""
    return _URL.sub(" ", text)


def strip_mentions_hashtags(text: str) -> str:
    """Delete ``@mentions`` and keep the word of each ``#hashtag`` without ``#``."""
    return _HASHTAG.sub(r"\1", _MENTION.sub("", text))


def lowercase(text: str) -> str:
    """Case-fold the text (Unicode-aware lowercasing, so ``ß`` becomes ``ss``)."""
    return text.casefold()


def remove_digits_and_symbols(text: str) -> str:
    """Keep letters, digits inside words, and internal apostrophes and hyphens.

    Every other character becomes a space. Apostrophes and hyphens that are not
    between two alphanumeric characters also become spaces. Tokens made only of
    digits (and leftover marks) are then deleted, so ``2004`` and ``5%`` vanish
    while ``mp3``, ``3g``, ``it's``, and ``well-known`` stay. Abbreviations with
    periods split into letters: ``u.s.`` becomes ``u s``.
    """
    text = _LOOSE_MARK.sub(" ", _SYMBOL.sub(" ", text))
    return _NUMBER_TOKEN.sub(" ", text)


def collapse_whitespace(text: str) -> str:
    """Join whitespace-separated pieces with single spaces and trim the ends."""
    return " ".join(text.split())


def remove_wire_tags(text: str) -> str:
    """Delete the agency markers of Reuters, AP, and AFP (case-sensitive).

    Both forms are removed: the tag ``(Reuters)`` and the dateline ``Reuters -``
    that often follows it. This is an optional step evaluated separately: the
    markers are content, but their frequency depends on topic. Other agencies,
    place datelines, and agency names inside links or words are kept.
    """
    return _WIRE_TAG.sub(" ", text)


NORMALIZATION_STEPS: list[tuple[str, Callable[[str], str]]] = [
    ("repair entities", repair_entities),
    ("strip HTML", strip_html),
    ("split backslashes", replace_backslashes),
    ("remove URLs", remove_urls),
    ("mentions and hashtags", strip_mentions_hashtags),
    ("lowercase", lowercase),
    ("digits and symbols", remove_digits_and_symbols),
    ("collapse whitespace", collapse_whitespace),
]


def normalize(
    text: str, steps: list[tuple[str, Callable[[str], str]]] = NORMALIZATION_STEPS
) -> str:
    """Apply ``steps`` in order; the default is the full normalization pipeline."""
    for _, step in steps:
        text = step(text)
    return text


def stratified_sample(
    frame: pd.DataFrame,
    labels: str,
    per_label: int,
    rng: np.random.Generator,
    exclude: pd.Index | None = None,
) -> pd.DataFrame:
    """Draw ``per_label`` rows of every label without replacement.

    Args:
        frame: Rows to sample from.
        labels: Name of the label column.
        per_label: Rows to draw for each label.
        rng: Seeded generator; the same seed and inputs give the same rows.
        exclude: Index labels that may not be drawn, for example an earlier sample.

    Returns:
        The sampled rows in their original index order.

    Raises:
        ValueError: If a label has fewer than ``per_label`` eligible rows.
    """
    eligible = frame if exclude is None else frame.loc[~frame.index.isin(exclude)]
    chosen = []
    for label, group in eligible.groupby(labels, sort=True, observed=True):
        if len(group) < per_label:
            raise ValueError(f"label {label!r} has {len(group)} rows, need {per_label}")
        chosen.append(group.index[rng.choice(len(group), size=per_label, replace=False)])
    return frame.loc[np.sort(np.concatenate(chosen))]


def vocabulary_change(before: set[str], after: set[str]) -> pd.Series:
    """Compare two vocabularies (sets of token types).

    Returns:
        Series with ``types_before``, ``types_after``, ``removed_share`` (types of
        ``before`` missing from ``after``) and ``new_share`` (types of ``after``
        missing from ``before``). Both shares divide by ``types_before`` and are
        NaN when ``before`` is empty.
    """
    size = len(before)
    return pd.Series(
        {
            "types_before": size,
            "types_after": len(after),
            "removed_share": len(before - after) / size if size else np.nan,
            "new_share": len(after - before) / size if size else np.nan,
        }
    )


def oov_rate(
    train_units: Iterable[Hashable], test_docs: Iterable[Sequence[Hashable]]
) -> pd.Series:
    """Measure how many test units are missing from the training vocabulary.

    Args:
        train_units: Units seen in training; their distinct values form the
            vocabulary.
        test_docs: Tokenized test documents.

    Returns:
        Series with ``test_units`` (all test tokens), ``oov_units``, ``token_rate``
        (``oov_units / test_units``), ``test_types`` (distinct test units),
        ``oov_types``, and ``type_rate``.

    Raises:
        ValueError: If the test documents contain no units.
    """
    vocabulary = set(train_units)
    counts = Counter(unit for doc in test_docs for unit in doc)
    if not counts:
        raise ValueError("test documents contain no units")
    oov = {unit: count for unit, count in counts.items() if unit not in vocabulary}
    total = sum(counts.values())
    return pd.Series(
        {
            "test_units": total,
            "oov_units": sum(oov.values()),
            "token_rate": sum(oov.values()) / total,
            "test_types": len(counts),
            "oov_types": len(oov),
            "type_rate": len(oov) / len(counts),
        }
    )


def collision_rates(types: Mapping[str, int], mapping: Callable[[str], str]) -> pd.Series:
    """Measure how often a stemmer or lemmatizer merges distinct word types.

    Args:
        types: Token count of every distinct original type.
        mapping: Function from a type to its root (stem or lemma).

    Returns:
        Series with ``types``, ``roots`` (distinct roots), ``collision_rate``
        (share of types whose root is shared with at least one other type),
        ``reduction`` (``1 - roots / types``), and ``token_collision_rate`` (the
        share of tokens whose type belongs to such a shared group).
    """
    roots = {word: mapping(word) for word in types}
    group_size = Counter(roots.values())
    collided = [word for word, root in roots.items() if group_size[root] > 1]
    total_tokens = sum(types.values())
    return pd.Series(
        {
            "types": len(roots),
            "roots": len(group_size),
            "collision_rate": len(collided) / len(roots),
            "reduction": 1 - len(group_size) / len(roots),
            "token_collision_rate": sum(types[word] for word in collided) / total_tokens,
        }
    )


def presence_mutual_information(X, y: np.ndarray) -> np.ndarray:
    """Mutual information in nats between each term's presence and the label.

    Presence is ``X > 0``, so term counts are ignored. For term ``j`` with
    presence ``P_j`` and label ``C``,
    ``I(P_j; C) = sum_{p, c} P(p, c) log(P(p, c) / (P(p) P(c)))`` with
    ``0 log 0 = 0``, computed for all columns at once from sparse contingency
    counts.

    Args:
        X: Document-term matrix (sparse or dense), one row per document.
        y: Label of each row.

    Returns:
        Array with one non-negative value per column of ``X``.
    """
    present = sparse.csr_matrix(X > 0, dtype=np.float64)
    classes, codes = np.unique(np.asarray(y), return_inverse=True)
    n = present.shape[0]
    onehot = sparse.csr_matrix((np.ones(n), (np.arange(n), codes)), shape=(n, len(classes)))
    joint_present = np.asarray((present.T @ onehot).todense()) / n
    class_share = np.bincount(codes, minlength=len(classes)) / n
    joint_absent = class_share - joint_present
    term_share = joint_present.sum(axis=1, keepdims=True)
    information = np.zeros(present.shape[1])
    for joint, marginal in [(joint_present, term_share), (joint_absent, 1 - term_share)]:
        expected = marginal * class_share
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(joint > 0, joint * np.log(joint / expected), 0.0)
        information += terms.sum(axis=1)
    return np.maximum(information, 0.0)


def sparsity(X) -> float:
    """Return ``1 - nnz / (n d)``, the share of zero entries in an ``n x d`` matrix.

    Raises:
        ValueError: If the matrix has no entries.
    """
    n, d = X.shape
    if n * d == 0:
        raise ValueError("sparsity is undefined for an empty matrix")
    nonzero = X.count_nonzero() if sparse.issparse(X) else np.count_nonzero(X)
    return 1.0 - nonzero / (n * d)


def sample_label_pairs(
    labels: np.ndarray, n_pairs: int, same: bool, rng: np.random.Generator
) -> np.ndarray:
    """Draw random pairs of distinct positions with equal or different labels.

    Pairs are drawn uniformly among the qualifying ordered pairs by rejection
    sampling, so a pair may repeat.

    Returns:
        Integer array of shape ``(n_pairs, 2)`` holding positions into ``labels``.
    """
    labels = np.asarray(labels)
    pairs = np.empty((0, 2), dtype=np.int64)
    while len(pairs) < n_pairs:
        candidates = rng.integers(0, len(labels), size=(2 * n_pairs, 2))
        equal = labels[candidates[:, 0]] == labels[candidates[:, 1]]
        keep = (candidates[:, 0] != candidates[:, 1]) & (equal if same else ~equal)
        pairs = np.vstack([pairs, candidates[keep]])
    return pairs[:n_pairs]


NOISE_TABLE_SIZE = 10_000_000


def _add_rows(matrix: np.ndarray, rows: np.ndarray, weights: np.ndarray, values: np.ndarray, repeat: int = 1) -> None:
    """Add ``weights[i] * values[i // repeat]`` to ``matrix[rows[i]]``, summing repeated rows.

    A sparse matrix with one column per row of ``values`` sums the
    contributions to each distinct target row in compiled code.
    """
    # Counting instead of sorting: rows are small non-negative integers.
    present = np.zeros(len(matrix), dtype=bool)
    present[rows] = True
    unique_rows = np.flatnonzero(present)
    position = np.cumsum(present)[rows] - 1
    source = np.repeat(np.arange(len(values)), repeat)
    spread = sparse.csr_matrix((weights, (position, source)), shape=(len(unique_rows), len(values)))
    matrix[unique_rows] += spread @ values


def train_skipgram(
    docs: Sequence[Sequence[str]],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    epochs: int = 5,
    negative: int = 5,
    sample: float = 1e-3,
    alpha: float = 0.025,
    min_alpha: float = 0.0001,
    batch_size: int = 4096,
    seed: int = RANDOM_STATE,
) -> tuple[dict[str, int], np.ndarray]:
    """Train skip-gram Word2Vec with negative sampling in NumPy.

    The model follows Mikolov et al. (2013). Every word ``w`` has an input
    vector ``v_w`` and an output vector ``u_w``. For each (center, context) pair
    within the window and ``negative`` noise words ``n_k`` drawn from the
    unigram distribution raised to the power 0.75 (through a table of
    ``NOISE_TABLE_SIZE`` slots), stochastic gradient ascent
    maximizes ``log s(u_context . v_center) + sum_k log s(-u_{n_k} . v_center)``,
    where ``s`` is the logistic function. Training follows the reference
    implementation's choices: words seen fewer than ``min_count`` times are
    dropped; frequent words are randomly discarded with keep probability
    ``(sqrt(f / t) + 1) * t / f`` for count ``f`` and ``t = sample * total``;
    each center word draws its own window size from 1 to ``window``; and the
    learning rate falls linearly from ``alpha`` to ``min_alpha``. Pairs are
    shuffled and updated in mini-batches of ``batch_size``, so a word that
    appears several times in a batch receives the sum of its gradients.
    Vectors are float32.

    Every random choice comes from ``np.random.default_rng(seed)`` and the
    vocabulary is ordered by count and then alphabetically, so the same inputs
    and seed give the same vectors in every process.

    Args:
        docs: Tokenized documents. Context windows never cross documents.
        vector_size, window, min_count, epochs, negative, sample, alpha,
            min_alpha, batch_size: Training settings described above.
        seed: Seed for initialization, subsampling, windows, negatives, and
            pair order.

    Returns:
        ``(vocabulary, vectors)``: a mapping from word to row and the float32
        input vectors, one row per vocabulary word. Both are empty when no word
        reaches ``min_count``.
    """
    rng = np.random.default_rng(seed)
    counts = Counter(token for doc in docs for token in doc)
    words = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
    vocabulary = {word: row for row, word in enumerate(words)}
    if not words:
        return vocabulary, np.zeros((0, vector_size), dtype=np.float32)
    frequency = np.array([counts[w] for w in words], dtype=np.float64)

    # Flatten the documents into one id stream with a document id per position.
    encoded = [np.array([vocabulary[t] for t in doc if t in vocabulary], dtype=np.int64) for doc in docs]
    ids = np.concatenate(encoded) if encoded else np.zeros(0, dtype=np.int64)
    doc_of = np.repeat(np.arange(len(encoded)), [len(e) for e in encoded])

    threshold = sample * frequency.sum()
    keep_probability = (
        np.minimum(1.0, (np.sqrt(frequency / threshold) + 1) * threshold / frequency)
        if sample > 0
        else np.ones_like(frequency)
    )
    # Noise words come from a table in which each word fills a share of slots
    # proportional to count**0.75, as in the original word2vec implementation.
    noise_weight = frequency**0.75
    noise_table = np.repeat(
        np.arange(len(words)),
        np.maximum(1, np.round(noise_weight / noise_weight.sum() * NOISE_TABLE_SIZE)).astype(np.int64),
    )

    input_vectors = ((rng.random((len(words), vector_size)) - 0.5) / vector_size).astype(np.float32)
    output_vectors = np.zeros((len(words), vector_size), dtype=np.float32)

    def epoch_pairs() -> np.ndarray:
        kept = rng.random(len(ids)) < keep_probability[ids]
        stream, docs_kept = ids[kept], doc_of[kept]
        span = window - rng.integers(0, window, size=len(stream))  # 1..window per center
        centers, contexts = [], []
        for offset in range(1, window + 1):
            same_doc = docs_kept[offset:] == docs_kept[:-offset]
            # Right context of the earlier word and left context of the later word.
            right = same_doc & (span[:-offset] >= offset)
            left = same_doc & (span[offset:] >= offset)
            centers += [stream[:-offset][right], stream[offset:][left]]
            contexts += [stream[offset:][right], stream[:-offset][left]]
        pairs = np.column_stack([np.concatenate(centers), np.concatenate(contexts)])
        return pairs[rng.permutation(len(pairs))]

    total_batches = None
    step = 0
    for _ in range(epochs):
        pairs = epoch_pairs()
        if total_batches is None:
            # The schedule assumes every epoch yields about as many pairs as the first.
            total_batches = max(1, epochs * int(np.ceil(len(pairs) / batch_size)))
        for start in range(0, len(pairs), batch_size):
            rate = alpha - (alpha - min_alpha) * min(step / total_batches, 1.0)
            step += 1
            center, context = pairs[start : start + batch_size].T
            noise = noise_table[rng.integers(0, len(noise_table), size=(len(center), negative))]
            targets = np.column_stack([context, noise])  # first column is the true context
            labels = np.zeros(targets.shape, dtype=np.float32)
            labels[:, 0] = 1.0
            v = input_vectors[center]
            u = output_vectors[targets]
            scores = 1.0 / (1.0 + np.exp(-np.einsum("bd,bkd->bk", v, u)))
            gradient = ((labels - scores) * rate).astype(np.float32)
            _add_rows(input_vectors, center, np.ones(len(center), dtype=np.float32), np.einsum("bk,bkd->bd", gradient, u))
            _add_rows(output_vectors, targets.ravel(), gradient.ravel(), v, repeat=targets.shape[1])
    return vocabulary, input_vectors


class MeanWordVectors(BaseEstimator, TransformerMixin):
    """Train Word2Vec on tokenized documents and average word vectors per document.

    ``fit`` trains skip-gram Word2Vec with negative sampling through
    :func:`train_skipgram`, which is seeded and deterministic. ``transform``
    returns the mean of a document's in-vocabulary word vectors as float32. A
    document with no in-vocabulary token, or no tokens, gets the zero vector;
    the number of such documents in the last ``transform`` call is stored as
    ``n_all_oov_``.

    Inputs are lists of token lists, so the transformer can sit in a
    scikit-learn pipeline and is refitted on each training fold. After ``fit``,
    ``vocabulary_`` maps each word to its row of ``vectors_``.
    """

    def __init__(
        self,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 2,
        epochs: int = 5,
        sg: int = 1,
        seed: int = RANDOM_STATE,
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.sg = sg
        self.seed = seed

    def fit(self, docs: Sequence[Sequence[str]], y=None) -> "MeanWordVectors":
        if self.sg != 1:
            raise ValueError("only skip-gram (sg=1) is implemented")
        self.vocabulary_, self.vectors_ = train_skipgram(
            docs,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            epochs=self.epochs,
            seed=self.seed,
        )
        return self

    def transform(self, docs: Sequence[Sequence[str]]) -> np.ndarray:
        output = np.zeros((len(docs), self.vector_size), dtype=np.float32)
        all_oov = 0
        for row, doc in enumerate(docs):
            known = [self.vocabulary_[token] for token in doc if token in self.vocabulary_]
            if known:
                output[row] = self.vectors_[known].mean(axis=0)
            else:
                all_oov += 1
        self.n_all_oov_ = all_oov
        return output
