# Data preprocessing: Time series and text

Preprocessing rarely gets much attention in a write-up, but it decides what a model
gets to see. Filling a gap invents values. A transformation changes which differences
look large. A cleaning rule can delete the one cue a classifier was relying on, and in
forecasting a careless step can let the future leak into the past. This book treats
each preprocessing choice as an experiment. For every step it states the assumption
behind it, measures what the step changes in real data, and then checks whether the
model downstream does any better.

Student name and student ID: Nguyễn Tuấn Hùng - 24127173.

## Data

Two public datasets with different kinds of structure carry the experiments.

| Part | Dataset | What it contains |
|---|---|---|
| (a) Time series | Beijing Multi-Site Air Quality [@chen2019beijing; @zhang2017cautionary], CC BY 4.0 | Hourly pollutant and weather readings from 12 Beijing monitoring sites, March 2013 to February 2017 |
| (b) Text | AG News [@zhang2015character], Hugging Face `fancyzhx/ag_news` at a pinned revision | 127,600 news titles and descriptions in four balanced topics |

The air-quality record suits time-series preprocessing because its gaps cluster in
time, a few pollution episodes account for much of its variance, and it has a clear
daily cycle. Its main pollutant, PM2.5, also matters for public health. AG News was
collected from web feeds, so the articles carry markup residue and agency tags next to
the words. Its topic labels depend mostly on vocabulary, which means a simple
classifier can show whether a cleaning step helped.
Each EDA chapter opens with the full description and provenance of its dataset.

## Chapters

The [time-series EDA](01_time_series_eda.ipynb) audits the air-quality record and
describes the gaps, the temporal dependence, and the changing level of PM2.5 and PM10.
The [time-series preprocessing](02_time_series_preprocessing.ipynb) chapter builds on
that audit to compare gap filling, transformations, decompositions, anomaly detectors,
and forecast features, keeping retrospective analyses apart from what a forecast may use.

The [text EDA](03_text_eda.ipynb) describes the raw AG News text: its markup residue,
near-duplicate articles, document lengths, vocabulary, and word frequencies. The
[text preprocessing](04_text_preprocessing.ipynb) chapter measures what normalization,
tokenization, stop-word removal, stemming, and vector representations change, and
whether a topic classifier benefits.

The [discussion](report.md) compares the evidence across both parts and states the
limits of each conclusion. Click any figure to enlarge it, and click again to close it.
