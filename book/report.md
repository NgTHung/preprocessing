# Results and discussion

The two parts of this book ask the same question of different data: does a
preprocessing step change what a model can learn, and in which direction? This chapter
gathers the answers, links each one to the table or figure that holds its evidence, and
states the limits that the experimental design places on it. Scores stay in the
notebooks; the links below point to them.

## Time series

The [time-series EDA](01_time_series_eda.ipynb) chose Wanshouxigong by gap length,
kept native gaps on the hourly grid, and took the candidate AR order from BIC because
the pointwise PACF band flags coefficients too small to matter at this sample size
([](#ts-eda-acf)). The station choice depends on the rule ([`rule_comparison`](#tbl-ts-eda-selection-scores)), so every
fitted parameter in the preprocessing chapter belongs to this station only.

The [preprocessing chapter](02_time_series_preprocessing.ipynb) supports these
choices:

- Gap filling ([](#ts-pre-gap-filling)). Linear interpolation wins the pre-declared
  rank rule ([`fill_selection`](#tbl-gap-fill-comparison)). On isolated artificial gaps several methods tie; on
  block gaps shaped like the native ones, linear interpolation is clearly best and
  higher-order fits overshoot ([](#fig-ts-fill-rmse)). Reconstruction errors are
  autocorrelated for almost every method. Linear interpolation reads later
  observations, so it completes the training series for the statistical tests only;
  forecast inputs use a causal forward fill. Filling leaves the targets' screened and
  BIC lag orders unchanged ([`chosen_fill_dependence_check`](#tbl-ts-pre-fill-summary)).
- Stationarity ([](#ts-pre-stationarity)). ADF, KPSS, and Phillips-Perron agree that
  both targets are level-stationary as observed, while every covariate needs one
  difference ([`stationarity_choice`](#tbl-ts-pre-stationarity-tests)). The tests do not address the changing variance
  seen in [](#fig-ts-rolling), and the Box-Cox fit [@box1964analysis] for pressure is
  numerically degenerate.
- Decomposition ([](#ts-pre-decomposition)). The lowest residual variance ratio belongs
  to a non-robust STL whose seasonal component overfits, with a strongly negative
  residual ACF at 24 hours. Robust STL keeps episodes in the residual and is the basis
  for the anomaly section; the weekly MSTL component absorbs episodes rather than a
  weekly cycle ([`decomposition_comparison`](#tbl-decomposition-comparison)).
- Anomalies ([](#ts-pre-anomalies)). The three detectors flag different hours with low
  Jaccard overlap ([`anomaly_overlap`](#tbl-anomaly-rates)). Episodes confirmed by two detectors include the
  nights of Lunar New Year and the Lantern Festival, which fits a fireworks hypothesis
  the data cannot confirm ([`anomaly_episodes`](#tbl-anomaly-rates)).
- Granger tests ([](#ts-pre-granger), advanced). Nearly every pair is significant after
  Benjamini-Hochberg correction, so the chapter reports effect sizes and draws only
  edges that remove at least 1% of the residual sum of squares
  ([](#fig-ts-granger-graph)). The edges are predictive, linear, and may reflect shared
  drivers such as the daily cycle.
- Forecasting ([](#ts-pre-forecast)). On the test interval the Random Forest improves on
  persistence by a few percent for PM2.5 and by about one percent for PM10
  ([`forecast_skill`](#tbl-forecast-selection)). On validation the selected PM10 configuration is worse than
  persistence, and the ablation shows that the long rolling windows hurt both targets
  while the covariates help most ([`forecast_ablation`](#tbl-forecast-selection)). The test interval was scored
  once with the declared protocol, and the model was not adjusted afterwards.

Open questions remain. A feature-group selection step declared in advance, a test of
whether the forecast differences are significant [@diebold1995comparing], and a second
station would each strengthen or weaken these conclusions.

## Text

The [text EDA](03_text_eda.ipynb) describes the raw published text, so its counts
include encoding residue. It supports these points for the preprocessing chapter:

- Data quality ([](#txt-eda-near-duplicates)). The splits are balanced and free of
  empty, repeated, or exactly shared texts, but about one test article in nine has a
  training article at TF-IDF cosine 0.9 or above, and roughly a tenth of those pairs
  carry different topics, mostly Business against Sci/Tech
  ([`agreement_by_similarity`](#tbl-agreement-by-similarity), [`conflict_pairs`](#tbl-agreement-by-similarity)). Test scores therefore include some
  near-copies of training text, and label noise caps attainable accuracy.
  Near-duplicates within the training split were not searched.
- Markup ([](#txt-eda-markup)). About a quarter of articles contain entities that lost
  their `&`, a tenth contain literal backslashes, and escaped Reuters links contribute
  frequent link fragments; mentions and hashtags are essentially absent
  ([`markup_prevalence`](#tbl-txt-eda-markup-prevalence)). Wire tags differ strongly by topic and could act as a source
  shortcut.
- Length ([](#txt-eda-lengths)). All topic pairs differ significantly, but every
  rank-biserial effect is small, so length is a weak topic signal ([`length_tests`](#tbl-length-tests)).
- Vocabulary ([](#txt-eda-vocabulary)). Function words and residue tokens fill the raw
  top-50 tables, while content tokens separate the topics clearly. At fixed token
  budgets, Sci/Tech has the highest type-token ratio and Business the lowest
  ([`budget_ttr`](#tbl-budget-ttr)).
- Zipf ([](#txt-eda-zipf)). With log-spaced ranks the exponent is close to 1, but an
  all-rank fit gives a much larger value and the curve bends away from a single power
  law at both ends ([`zipf_fit_comparison`](#tbl-txt-eda-zipf-fit-comparison), [](#fig-txt-zipf)).

The [preprocessing chapter](04_text_preprocessing.ipynb) scores every variant on the
same 30,000 training articles and five folds, with learned transforms fitted inside the
folds, and reads the test split only for tokenizer OOV and one final evaluation
([](#txt-pre-protocol)). It supports these conclusions:

- Normalization ([](#txt-pre-normalization)). Lowercasing and removing digits and
  symbols shrink the vocabulary to under half its raw size and give the only clear
  classification gain ([`normalization_effects`](#tbl-normalization-effects), [`normalization_cv`](#tbl-txt-pre-normalization-cv)). Repairing
  entities, stripping HTML, and splitting backslashes clean about a third of articles
  but slightly lower macro-F1 on their own, because escaped stock-quote links were
  topic cues for Business and Sci/Tech. Removing wire tags and datelines lowers
  macro-F1 on all five folds, so the source shortcut found in the EDA is real, though
  smaller than the gain from normalization. Scores with the markers kept overstate
  accuracy on text from other sources.
- Tokenization ([](#txt-pre-tokenization)). Word-level OOV on the test split is small
  by tokens and large by types, as Zipf's law predicts; characters and a 30,000-entry
  BPE vocabulary have no unknown units, and BPE splits few words. The sentence-level
  rate measures repeated sentences, not coverage, and is not comparable with the others
  ([`tokenization_comparison`](#tbl-txt-pre-tokenization-comparison)).
- Stop words ([](#txt-pre-stop-words)). Removal shortens articles a lot and the
  vocabulary very little, leaves mean MI almost unchanged, and helps Naive Bayes but
  not logistic regression beyond fold noise. Several stop words (`its`, `his`, `he`)
  rank among the most informative terms ([`stop_word_summary`](#tbl-txt-pre-stop-word-summary), [`stop_word_mi`](#tbl-txt-pre-stop-word-summary),
  [`stop_word_cv`](#tbl-txt-pre-stop-word-summary)).
- Stemming and lemmatization ([](#txt-pre-stemming)). Porter and Snowball merge about
  half of the word types, including unrelated words such as `general` and `generous`;
  WordNet merges fewer and more accurately. No method changes classification beyond
  fold noise at this training size ([`collision_table`](#tbl-txt-pre-collision-table), [`stemming_cv`](#tbl-txt-pre-collision-table)).
- Representations ([](#txt-pre-representations)). Silhouette and same-topic cosine
  favor averaged Word2Vec vectors, while sparse unigram TF-IDF classifies best; bigrams
  and trigrams add features faster than evidence. Separation measured in a feature
  space and accuracy of a linear model are different properties
  ([`representation_summary`](#tbl-txt-pre-representation-summary), [`representation_cv`](#tbl-txt-pre-representation-cv)).
- Sentence Transformer ([](#txt-pre-embeddings), advanced). Pretrained
  `all-MiniLM-L6-v2` embeddings, pinned to a model revision, cluster by topic far
  better than TF-IDF and classify better with `LinearSVC` when both are trained on the
  same 8,000 articles ([`clustering_comparison`](#tbl-txt-pre-clustering-comparison), [`embedding_cv`](#tbl-txt-pre-clustering-comparison)). No test article was
  truncated.
- Final evaluation ([](#txt-pre-final)). The pipeline selected by the pre-declared rule
  (full normalization, unigram TF-IDF, no stop-word removal or stemming) beats raw text
  on the test split in the same direction as cross-validation, and excluding test
  articles with a near-copy in training barely changes any score ([`final_results`](#tbl-txt-pre-final-results),
  [`final_per_class_f1`](#tbl-txt-pre-final-results)).

These conclusions have limits. The comparisons use a 30,000-article subset for
runtime, and the Sentence Transformer comparison an 8,000-article subset because
embeddings are computed on CPU in CI, so the ranking of TF-IDF and embeddings may
change with more labeled data. Choices were made greedily one decision at a time, so
interactions between steps were not searched. Each test score comes from one fit on one
split. Part-of-speech tags for the WordNet lemmatizer come from lowercase text without
punctuation, which lowers their accuracy.

## Reproducibility

Every result regenerates from the locked environment in `uv.lock`, the seed
`RANDOM_STATE` in `src/preprocessing/__init__.py`, and the pinned data sources: the
checksum-verified UCI archive for part (a), and fixed Hugging Face revisions of AG News
and `all-MiniLM-L6-v2` for part (b). The NLTK data index is the one unpinned resource,
so the text preprocessing chapter prints the resource names it downloads. Each notebook
runs top to bottom in a fresh kernel, and the continuous-integration build executes all
four before publishing. The repository README gives the commands.

AI assisted the implementation and narrative of all four chapters, including the
gap-mask, gap-filling, Ljung-Box, rolling-window, and wind-component helpers; the
descriptive tokenizer, pairwise Mann-Whitney helper, fixed-budget TTR sampler, Zipf fit,
and near-duplicate search; and the normalization steps, OOV, collision-rate,
mutual-information, sparsity, and pair-sampling helpers, the fold-local Word2Vec
transformer, and the CPU-only embedding setup. The evidence remains in executable
notebook cells, and focused tests in `tests/` check lag spacing, pair counts,
covariance normalization, mask selection, fill behavior, agreement with the statsmodels
Ljung-Box statistic, trailing-window alignment, entity repair on AG News patterns,
agreement with the scikit-learn mutual information score, empty and all-OOV inputs,
label constraints on sampled pairs, and Word2Vec reproducibility across processes.
These checks do not establish student understanding or a completed human review; the
student must be able to explain the submitted code and its statistical limitations at
the oral exam.
