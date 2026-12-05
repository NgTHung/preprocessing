# Data preprocessing: Time series and text

Preprocessing is usually the least visible part of an analysis, yet it decides what a
model can see. Filling a gap invents values, a transformation changes which differences
count as large, and a cleaning rule can remove the very cue a classifier relied on.
In forecasting, a step can also leak the future into the past. This book treats each
preprocessing choice as an experiment: it states what the step assumes, measures what
it changes in real data, and checks whether the change helps the model that comes
after it.

Student name and student ID: TODO.

## Data

Two public datasets with different kinds of structure carry the experiments.

| Part | Dataset | What it contains |
|---|---|---|
| (a) Time series | Beijing Multi-Site Air Quality [@chen2019beijing; @zhang2017cautionary], CC BY 4.0 | Hourly pollutant and weather readings from 12 Beijing monitoring sites, March 2013 to February 2017 |
| (b) Text | AG News [@zhang2015character], Hugging Face `fancyzhx/ag_news` at a pinned revision | 127,600 news titles and descriptions in four balanced topics |

The air-quality record is a natural test for time-series preprocessing: it has native
gaps that cluster in time, pollution episodes that dominate its variance, and a daily
cycle, and its main pollutant, PM2.5, matters for public health. AG News is a natural
test for text preprocessing: it was collected from web feeds, so it carries markup
residue and agency tags alongside the words, and its topic labels depend on vocabulary,
which makes the effect of each cleaning step measurable with a simple classifier.
Each EDA chapter opens with the full description and provenance of its dataset.

## Chapters

The [time-series EDA](01_time_series_eda.ipynb) audits the air-quality record and
describes the gaps, the temporal dependence, and the changing level of PM2.5 and PM10.
The [time-series preprocessing](02_time_series_preprocessing.ipynb) chapter builds on
that audit to compare gap filling, transformations, decompositions, anomaly detectors,
and forecast features, keeping retrospective analyses apart from what a forecast may use.

The [text EDA](03_text_eda.ipynb) describes the raw AG News text, from markup residue
and near-duplicate articles to vocabulary and word frequencies. The
[text preprocessing](04_text_preprocessing.ipynb) chapter measures what normalization,
tokenization, stop-word removal, stemming, and vector representations change, and
whether a topic classifier benefits.

The [discussion](report.md) compares the evidence across both parts and states the
limits of each conclusion. Click any figure to enlarge it, and click again to close it.
