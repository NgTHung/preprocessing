# Data preprocessing

A Jupyter Book for the HCMUS Data Mining course that tests how preprocessing choices
change what a model learns. Part (a) works with hourly air-quality readings from
Beijing; part (b) works with AG News articles. Each chapter is an executed notebook
that keeps the method, the code, its output, and the interpretation together.

Student name: Nguyễn Tuấn Hùng. Student ID (MSSV): 24127173.

- [Published book](https://ngthung.github.io/preprocessing/)
- [Course assignment](docs/preprocessing.md) (Vietnamese)

## Data

| Part | Dataset | What it contains |
|---|---|---|
| (a) Time series | [Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data), UCI, DOI [10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G), CC BY 4.0 | Hourly pollutant and weather readings at 12 stations, March 2013 to February 2017 |
| (b) Text | [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) on Hugging Face, revision `eb185aade064a813bc0b7f42de02595523103ca4` | 120,000 training and 7,600 test news articles in four topics |

You don't need to download anything by hand. The notebooks fetch the UCI archive
(and verify its checksum), the pinned AG News revision, the NLTK resources, and the
pinned [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
model (about 90 MB) on first run, and cache them under `data/raw/`. Nothing in
`data/` is committed. The assignment prefers data hosted on Hugging Face or Kaggle;
the air-quality data comes from UCI because that is where it is published.

Cite the air-quality data as Zhang et al., "Cautionary tales on air-quality
improvement in Beijing", Proceedings of the Royal Society A, 2017, and AG News as
Zhang, Zhao, and LeCun, "Character-level Convolutional Networks for Text
Classification", NeurIPS 2015. The AG News card states no license; the source
[AG corpus](http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html) is
for research and non-commercial use.

## Reproduce the book

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Node.js](https://nodejs.org/) 24. uv installs Python 3.12 and the exact package
versions in `uv.lock`; Node runs the Jupyter Book site tools. Run everything from the
repository root. The commands are PowerShell; in other shells, set
`PYTHONUTF8=1` the usual way.

1. Install the environment. The `embeddings` extra adds CPU-only PyTorch and
   `sentence-transformers` for the Sentence Transformer section.

   ```powershell
   uv sync --locked --extra embeddings
   ```

2. Build the book. This executes all four notebooks (about 15 minutes on a 14-thread
   desktop CPU, plus the first downloads) and fails on any warning.

   ```powershell
   $env:PYTHONUTF8 = "1"
   uv run --locked --directory book jupyter book build --html --execute --strict --execute-parallel 1 --ci
   ```

   `PYTHONUTF8` stops Windows from mangling symbols in notebook output.

3. Look at the result. The HTML is in `book/_build/html/`; serve it with

   ```powershell
   uv run --locked python -m http.server 8000 --directory book/_build/html
   ```

   and open <http://localhost:8000>. For a live preview while editing, use
   `uv run --locked --directory book jupyter book start --execute` instead.

The build caches notebook execution. After you change data, a helper in
`src/preprocessing/`, or a dependency, clear the cache so the notebooks run again:

```powershell
uv run --locked --directory book jupyter book clean --execute --yes
```

To work in the notebooks interactively, run `uv run --locked jupyter lab`. Every
random step is seeded with `RANDOM_STATE` from `src/preprocessing/__init__.py`, so
a rerun gives the same numbers. If you prefer pip, `requirements.txt` lists the same
versions; add `--extra-index-url https://download.pytorch.org/whl/cpu` for the CPU
PyTorch wheel, then install this package with `pip install -e .`.

## What is where

| Path | Contents |
|---|---|
| [book/index.md](book/index.md) | Introduction and chapter guide |
| [book/01_time_series_eda.ipynb](book/01_time_series_eda.ipynb) | Air-quality audit, gaps, temporal patterns, ACF and PACF |
| [book/02_time_series_preprocessing.ipynb](book/02_time_series_preprocessing.ipynb) | Gap filling, stationarity, decomposition, anomalies, Granger tests, forecasting |
| [book/03_text_eda.ipynb](book/03_text_eda.ipynb) | AG News audit, markup residue, lengths, vocabulary, Zipf |
| [book/04_text_preprocessing.ipynb](book/04_text_preprocessing.ipynb) | Normalization, tokenization, stop words, stemming, representations, Sentence Transformer |
| [book/report.md](book/report.md) | Discussion comparing the results of both parts |
| [src/preprocessing/](src/preprocessing/) | Shared helpers: data loaders, statistics, text processing, figures |
| [tests/](tests/) | Tests for the helpers |

The project uses only libraries the assignment allows or names. Where those
libraries lack a method, `src/preprocessing/` implements it: the Phillips-Perron
test, skip-gram Word2Vec, HTML text extraction, and the word-cloud layout.

## Maintenance

Check the helpers before rebuilding:

```powershell
uv run --locked ruff check src tests
uv run --locked pytest
```

When you change dependencies in `pyproject.toml`, regenerate the lock file and the
pip export, and commit all three together:

```powershell
uv lock
uv export --locked --no-hashes --no-emit-project --extra embeddings --output-file requirements.txt
```

The [pages workflow](.github/workflows/pages.yml) runs the same checks and build on
a fresh runner. Pull requests only build; pushes to `main` also deploy to GitHub
Pages (set the Pages source to GitHub Actions in the repository settings).
[AGENTS.md](AGENTS.md) has the development rules and
[docs/WRITING_GUIDE.md](docs/WRITING_GUIDE.md) the writing conventions.
