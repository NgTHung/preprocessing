# Results and discussion

The two parts of this book ask the same question of different data: does a
preprocessing step change what a model can learn, and in which direction? This chapter
gathers the answers, compares the techniques within each part and across the two
parts, and states the limits that the experimental design places on each conclusion.
The tables below are embedded from the chapters that compute them, so every number
comes from an executed notebook cell; the links in the text point to further evidence.

## Time series

The [time-series EDA](01_time_series_eda.ipynb) chose Wanshouxigong by gap length and
kept native gaps on the hourly grid. It computed two candidate AR orders: the order
from the PACF band rule, which the brief asks for, and the BIC order, because with
about 17,000 hourly observations the pointwise PACF band flags coefficients too small
to matter ([](#ts-eda-acf)). The forecast scores both orders on validation instead of
adopting either rule outright. The station choice depends on the rule
([`rule_comparison`](#tbl-ts-eda-selection-scores)), so every fitted parameter in the
preprocessing chapter belongs to this station only.

The [preprocessing chapter](02_time_series_preprocessing.ipynb) supports these
choices:

- Gap filling ([](#ts-pre-gap-filling)). Linear interpolation wins the pre-declared
  rank rule ([](#tbl-ts-summary-fill)). On isolated artificial gaps several methods
  tie; on block gaps shaped like the native ones, linear interpolation is clearly best
  and higher-order fits overshoot ([](#fig-ts-fill-rmse)). Reconstruction errors are
  autocorrelated for almost every method. Linear interpolation reads later
  observations, so it completes the training series for the statistical tests only;
  forecast inputs use a causal forward fill. Filling leaves the targets' screened and
  BIC lag orders unchanged ([`chosen_fill_dependence_check`](#tbl-ts-pre-fill-summary)).
- Stationarity ([](#ts-pre-stationarity)). ADF, KPSS, and Phillips-Perron agree that
  both targets are level-stationary as observed, while every covariate needs one
  difference ([`stationarity_choice`](#tbl-ts-pre-stationarity-tests)). The tests do
  not address the changing variance seen in [](#fig-ts-rolling), and the Box-Cox fit
  [@box1964analysis] for pressure is numerically degenerate.
- Decomposition ([](#ts-pre-decomposition)). The lowest residual variance ratio belongs
  to a non-robust STL whose seasonal component overfits, with a strongly negative
  residual ACF at 24 hours. Robust STL keeps episodes in the residual and is the basis
  for the anomaly section: its deseasonalized series feeds the Z-score detector, and
  its residual, the series that is both deseasonalized and detrended, feeds the STL
  residual detector. The detrended-only series keeps the daily cycle and is not used.
  The weekly MSTL component absorbs episodes rather than a weekly cycle
  ([`decomposition_comparison`](#tbl-decomposition-comparison)).
- Anomalies ([](#ts-pre-anomalies)). The three detectors flag different shares of the
  record ([](#tbl-ts-summary-diagnostics)) and different hours, with low Jaccard
  overlap ([`anomaly_overlap`](#tbl-anomaly-rates)). Episodes confirmed by two
  detectors include the nights of Lunar New Year and the Lantern Festival, which fits
  a fireworks hypothesis the data cannot confirm
  ([`anomaly_episodes`](#tbl-anomaly-rates)).
- Granger tests ([](#ts-pre-granger), advanced). Most pairs are significant after
  Benjamini-Hochberg correction, nearly all in the pairwise tests and about three
  quarters in the conditional tests ([](#tbl-ts-summary-granger)), so the chapter
  reports effect sizes and draws only edges that remove at least 1% of the residual
  sum of squares ([](#fig-ts-granger-graph)). The edges are predictive, linear, and
  may reflect shared drivers such as the daily cycle.
- Forecasting ([](#ts-pre-forecast)). On the test interval the Random Forest improves
  on persistence by a few percent for PM2.5 and by about one percent for PM10
  ([](#tbl-ts-summary-forecast)). On validation the selected PM10 configuration is
  worse than persistence. The chosen lag span equals the PACF band-rule order for PM10
  but not for PM2.5, where a shorter span scored better; across all candidate spans
  validation MAE varies by less than 5% ([](#fig-ts-span-mae)). In the ablation,
  removing the covariates raises validation MAE the most, while removing the rolling
  statistics lowers it for both targets ([](#tbl-ts-summary-ablation)). That ablation
  drops the 24-, 168-, and 720-hour windows together, so it does not show which window
  hurts; the chapter offers the longer windows only as a possible explanation. The
  test interval was scored once with the declared protocol, and the model was not
  adjusted afterwards.

### Key measurements

:::{embed} #tbl-ts-summary-fill
:remove-input: true
:::

:::{embed} #tbl-ts-summary-diagnostics
:remove-input: true
:::

:::{embed} #tbl-ts-summary-granger
:remove-input: true
:::

:::{embed} #tbl-ts-summary-forecast
:remove-input: true
:::

:::{embed} #tbl-ts-summary-ablation
:remove-input: true
:::

Open questions remain. A feature-group selection step declared in advance, a test of
whether the forecast differences are significant [@diebold1995comparing], and a second
station would each strengthen or weaken these conclusions.

## Text

The [text EDA](03_text_eda.ipynb) describes the raw published text, so its counts
include encoding residue. It supports these points for the preprocessing chapter:

- Data quality ([](#txt-eda-near-duplicates)). The splits are balanced and free of
  empty, repeated, or exactly shared texts, but about one test article in nine has a
  training article at TF-IDF cosine 0.9 or above, and roughly a tenth of those pairs
  carry different topics, about half of them Business against Sci/Tech
  ([`agreement_by_similarity`](#tbl-agreement-by-similarity),
  [`conflict_pairs`](#tbl-agreement-by-similarity)). Test scores include
  some near-copies of training text, and label noise caps attainable accuracy.
  Near-duplicates within the training split were not searched.
- Markup ([](#txt-eda-markup)). About a quarter of articles contain entities that lost
  their `&`, a tenth contain literal backslashes, and escaped tags occur in every
  topic, mostly bold and link tags; Reuters stock-quote links occur only in Business
  articles and contribute frequent link fragments. Mentions and hashtags are
  essentially absent ([`markup_prevalence`](#tbl-txt-eda-markup-prevalence)). Wire
  tags differ strongly by topic and could act as a source shortcut.
- Length ([](#txt-eda-lengths)). All topic pairs differ significantly, but every
  rank-biserial effect is small, so length is a weak topic signal
  ([`length_tests`](#tbl-length-tests)).
- Vocabulary ([](#txt-eda-vocabulary)). Function words and residue tokens fill the raw
  top-50 tables, while content tokens separate the topics clearly. At fixed token
  budgets, Sci/Tech has the highest type-token ratio and Business the lowest
  ([`budget_ttr`](#tbl-budget-ttr)).
- Zipf ([](#txt-eda-zipf)). With log-spaced ranks the exponent is close to 1, but an
  all-rank fit gives a much larger value and the curve bends away from a single power
  law at both ends ([`zipf_fit_comparison`](#tbl-txt-eda-zipf-fit-comparison),
  [](#fig-txt-zipf)).

The [preprocessing chapter](04_text_preprocessing.ipynb) scores every variant on the
same 30,000 training articles and five folds, with learned transforms fitted inside the
folds, and reads the test split only for tokenizer OOV and one final evaluation
([](#txt-pre-protocol)). [](#tbl-txt-summary-decisions) collects the paired
cross-validated effect of every decision. It supports these conclusions:

- Normalization ([](#txt-pre-normalization)). Lowercasing and removing digits and
  symbols shrink the vocabulary to under half its raw size and give the only clear
  classification gain ([`normalization_effects`](#tbl-normalization-effects),
  [`normalization_cv`](#tbl-txt-pre-normalization-cv)). Entity repair, backslash
  splitting, and symbol removal are the only steps that move the word-count
  distribution ([`length_by_step`](#tbl-normalization-effects)). Repairing entities,
  stripping HTML, and splitting backslashes clean about a third of articles but
  slightly lower macro-F1 on their own. A plausible reason, not isolated by the
  experiment, is that residue fragments such as the Business-only stock-quote links
  act as topic cues. Removing the agency tags and datelines lowers macro-F1 against
  the full pipeline on four of five folds, by more than the fold standard deviation of
  the difference on average ([`wire_tag_folds`](#tbl-txt-pre-normalization-cv)). The
  source shortcut found in the EDA is measurable but smaller than the gain from
  normalization. Scores with the markers kept overstate accuracy on text from
  other sources.
- Tokenization ([](#txt-pre-tokenization)). Word-level OOV on the test split is small
  by tokens and large by types, as Zipf's law predicts; characters and a 30,000-entry
  BPE vocabulary have no unknown units, and BPE splits few words. The sentence-level
  rate measures repeated sentences, not coverage, and is not comparable with the
  others ([`tokenization_comparison`](#tbl-txt-pre-tokenization-comparison)).
- Stop words ([](#txt-pre-stop-words)). Removal shortens articles a lot and the
  vocabulary very little, leaves mean MI almost unchanged, and helps Naive Bayes but
  not logistic regression beyond fold noise. Several stop words (`its`, `his`, `he`)
  rank among the most informative terms
  ([`stop_word_summary`](#tbl-txt-pre-stop-word-summary),
  [`stop_word_mi`](#tbl-txt-pre-stop-word-summary),
  [`stop_word_cv`](#tbl-txt-pre-stop-word-summary)).
- Stemming and lemmatization ([](#txt-pre-stemming)). Porter and Snowball merge about
  half of the word types, including unrelated words: both map `university` and
  `universe` to one stem, and Porter also merges `general` and `generous`
  ([`probe_words`](#tbl-txt-pre-collision-table)); WordNet merges fewer and more
  accurately. No method changes classification beyond fold noise at this training
  size ([`collision_table`](#tbl-txt-pre-collision-table),
  [`stemming_cv`](#tbl-txt-pre-collision-table)).
- Representations ([](#txt-pre-representations)). Silhouette and same-topic cosine
  favor averaged Word2Vec vectors, while sparse unigram TF-IDF classifies best; bigrams
  and trigrams add features faster than evidence. Separation measured in a feature
  space and accuracy of a linear model are different properties
  ([](#tbl-txt-pre-representation-summary)).
- Sentence Transformer ([](#txt-pre-embeddings), advanced). Pretrained
  `all-MiniLM-L6-v2` embeddings, pinned to a model revision, cluster by topic far
  better than TF-IDF ([`clustering_comparison`](#tbl-txt-pre-clustering-comparison)).
  With `LinearSVC` trained on the same 8,000 articles, their mean cross-validated gain
  over TF-IDF does not exceed its fold standard deviation, so the chapter's selection
  rule does not establish a classification advantage
  ([`embedding_cv`](#tbl-txt-pre-clustering-comparison)); the single test split shows
  a difference of the same sign. No test article was truncated.
- Final evaluation ([](#txt-pre-final)). The pipeline selected by the pre-declared
  rule (full normalization, unigram TF-IDF with `min_df=2`, no stop-word removal or
  stemming) beats raw text on the test split in the same direction as
  cross-validation, with a smaller gain, and excluding test articles with a near-copy
  in training barely changes any score ([](#tbl-txt-summary-test)).

### Key measurements

:::{embed} #tbl-txt-summary-decisions
:remove-input: true
:::

:::{embed} #tbl-txt-pre-representation-summary
:remove-input: true
:::

:::{embed} #tbl-txt-summary-test
:remove-input: true
:::

These conclusions have limits. The comparisons use a 30,000-article subset for
runtime, and the Sentence Transformer comparison an 8,000-article subset because
embeddings are computed on CPU in CI. So the comparison of TF-IDF and embeddings
covers only 8,000 training articles and `LinearSVC`; it was not repeated
with more labeled data or with logistic regression. Choices were made greedily one
decision at a time, so interactions between steps were not searched. Each test score
comes from one fit on one split. Part-of-speech tags for the WordNet lemmatizer come
from lowercase text without punctuation, which lowers their accuracy.

## Comparing the two parts

The two parts use different data, models, and metrics, so their scores cannot be
compared directly. Their findings can be, and several of them show up in both parts.

- The gains from preprocessing are small next to the baselines. The forecast removes a few
  percent of the persistence error for PM2.5 and about one percent for PM10
  ([](#tbl-ts-summary-forecast)), and normalization raises text macro-F1 by less than
  one point ([](#tbl-txt-summary-decisions)). In both parts a simple baseline already
  captures most of the signal: the last observed hour for air quality, and raw word
  counts for news topics.
- The steps that helped pooled equivalent evidence, and the steps that discarded
  evidence or added sparse features did not. Lowercasing and digit and symbol removal merge spellings of the same
  word, and the covariates add weather information the target's own history lacks.
  Stemming, stop-word removal for logistic regression, and the calendar and
  decomposition features change little. Bigrams and trigrams and the rolling-statistics
  group both lower the score. For n-grams the text chapter attributes this to rare
  features that add parameters faster than evidence; for the rolling windows the
  time-series chapter offers a similar explanation, regimes in long windows that do not
  recur, without testing it window by window.
- Removing what looks like noise did not help by default. Markup cleanup on its own
  slightly lowers macro-F1, and the anomaly detectors flag hours that may record real
  pollution episodes, so the text pipeline keeps the cleanup only for interpretability
  and the time-series chapter flags anomalies without removing them.
- Leakage takes different forms. In the time series it comes from the future:
  interpolation, centered moving averages, and two-sided STL read later hours, so the
  forecast uses a chronological split, a causal forward fill, trailing windows, and a
  training-only seasonal profile. In the text it comes from fitted state: vocabularies,
  IDF weights, BPE merges, and Word2Vec vectors are fitted inside each fold, while
  deterministic text steps can run before splitting. Near-duplicate articles across
  the splits play the role that autocorrelation plays in hourly data: both make
  held-out observations less independent than they look.
- The protocols differ in what they can resolve. Stratified five-fold cross-validation
  gives the text part a fold-to-fold spread for every paired difference, so a declared
  rule (gain larger than its fold standard deviation) can reject small gains. Seasonal
  dependence limits the time series to one validation year, which yields one MAE per
  option and no spread, so small differences between lag spans cannot be ranked. Both
  parts score the test data once.
- With samples this large, almost every test is significant. All six topic pairs differ in length, most
  Granger pairs are significant, and the stationarity tests run on about 17,000 hours.
  Both parts report effect sizes alongside p-values: rank-biserial
  correlations, the share of residual variance removed, MAE skill, and paired macro-F1
  differences.
- Each dataset carries a shortcut tied to how it was collected. AG News agency markers
  predict the topic, and Lunar New Year and heating-season indicators mark periods with
  unusual pollution. The markers raise AG News scores but would not transfer to other
  sources, and the calendar effects are hypotheses that these data cannot separate from
  weather.

## Reproducibility

Every result regenerates from the locked environment in `uv.lock`, the seed
`RANDOM_STATE` in `src/preprocessing/__init__.py`, and the pinned data sources: the
checksum-verified UCI archive for part (a), and fixed Hugging Face revisions of AG News
and `all-MiniLM-L6-v2` for part (b). The brief prefers data hosted on Hugging Face or
Kaggle; the air-quality archive is downloaded from UCI, its original publisher, and is
not pushed to the repository. The NLTK data index is the one unpinned resource, so the
text preprocessing chapter prints the resource names it downloads. Each notebook runs
top to bottom in a fresh kernel, and the continuous-integration build executes all
four before publishing. The repository README gives the commands.

The project uses the libraries the brief allows or names. Where an analysis needs a
method those libraries lack, a project helper implements it: the Phillips-Perron test
(`phillips_perron`, with MacKinnon p-values from statsmodels), skip-gram Word2Vec with
negative sampling in NumPy (`train_skipgram`), HTML text extraction with the standard
library's `html.parser` (`strip_html`), and the word-cloud layout with Matplotlib
(`word_cloud_image`).

AI assisted the implementation and narrative of all four chapters, including the
gap-mask, gap-filling, Ljung-Box, Phillips-Perron, rolling-window, and wind-component
helpers; the descriptive tokenizer, pairwise Mann-Whitney helper, fixed-budget TTR
sampler, Zipf fit, near-duplicate search, and word-cloud layout; the normalization
steps, HTML text extractor, OOV, collision-rate, mutual-information, sparsity, and
pair-sampling helpers, the skip-gram trainer and fold-local Word2Vec transformer, and
the CPU-only embedding setup; and the click-to-enlarge figure helper in `figures.py`,
which every chapter uses. The evidence remains in executable notebook cells, and
focused tests in `tests/` check lag spacing, pair counts, covariance normalization,
mask selection, fill behavior, agreement with the statsmodels Ljung-Box statistic,
agreement with reference Phillips-Perron statistics from the `arch` package,
trailing-window alignment, entity repair on AG News patterns, HTML text nodes,
agreement with the scikit-learn mutual information score, empty and all-OOV inputs,
label constraints on sampled pairs, Word2Vec vocabulary order, topic structure, and
reproducibility across processes, and, in `test_figures.py`, the figure markup,
escaped alt text, word-cloud determinism, and deterministic output. These checks do
not establish student understanding or a completed human review; the student must be
able to explain the submitted code and its statistical limitations at the oral exam.
