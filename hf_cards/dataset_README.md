---
language:
- sv
license: cc-by-sa-4.0
pretty_name: Swedish Grammaticality Scoring Dataset
size_categories:
- 10K<n<100K
task_categories:
- text-classification
source_datasets:
- sprakbanken-se/superlim-2
- wikimedia/wikipedia
tags:
- grammaticality
- grammatical-error-detection
- swedish
---

# Swedish Grammaticality Scoring Dataset

This dataset contains Swedish sentences and paragraphs with target scores from 0 to 1. It was prepared for training and evaluating the [Swedish Grammaticality Scorer](https://huggingface.co/vemulayagnitha05/swedish-grammar-score).

The scores are constructed from source labels and rule-based corruption operations. They are not ratings collected from human annotators. This distinction matters when interpreting model performance.

Load the dataset with:

```python
from datasets import load_dataset

dataset = load_dataset("vemulayagnitha05/swedish-grammar-score-data")
```

The construction code is in the [GitHub repository](https://github.com/vemulayagnitha05/swedish-grammar-score), mainly `src/build_dataset.py` and `src/corruptions.py`. The build uses seed 42.

## Splits and sources

| Split | Total rows | DaLAJ sentences | DaLAJ paragraphs | Clean Wikipedia | Corrupted Wikipedia |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 67,187 | 35,231 | 7,000 | 10,052 | 14,904 |
| Validation | 7,371 | 4,655 | 800 | 963 | 953 |
| Test | 7,085 | 4,326 | 800 | 985 | 974 |

The original DaLAJ train, development and test splits are retained; the development split is named `validation` here. Wikipedia articles are assigned to splits using a seeded hash of the article ID, so an article is assigned to only one split.

## Fields

| Field | Meaning |
| --- | --- |
| `id` | Unique row identifier |
| `pair_id` | Identifier shared by related clean and altered examples; null for individual DaLAJ sentences |
| `text` | Swedish sentence or paragraph |
| `score` | Constructed target between 0 and 1 |
| `label` | Broad label: `good` or `poor` |
| `error_types` | Source error tags or names of synthetic changes |
| `source` | `dalaj_real`, `dalaj_paragraph`, `wiki_clean` or `wiki_synth` |

## How the examples were prepared

### DaLAJ-GED-Superlim 2.0

The DaLAJ data is accessed through the `dalaj-ged-superlim` configuration of [sprakbanken-se/superlim-2](https://huggingface.co/datasets/sprakbanken-se/superlim-2). Sentences shorter than four words are excluded and whitespace is normalized. The source train, development and test splits are retained.

The original binary labels are mapped to continuous targets. Sentences labelled correct receive 0.96. For sentences labelled erroneous, the mapping is 0.68 for punctuation-only errors (`P`), 0.40, 0.44, 0.48 or 0.50 for a single `S`, `M`, `L` or `O` tag, and 0.28 when two or more tags are present. These values are design choices for this project, not scores supplied by the original dataset authors.

Additional multi-sentence examples are made by joining two or three sentences from the same split. A paragraph made only from correct sentences receives 0.97. A paragraph that includes learner errors receives a constructed score between 0.15 and 0.75, based on the selected error scores and the number of sentences.

### Swedish Wikipedia

The source is the `20231101.sv` dump in [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), using the first of its five data shards. Paragraphs are filtered by length and text format, whitespace is normalized, and some paragraphs are shortened to their first two sentences. At most one paragraph is selected from each article. Clean paragraphs receive a target sampled between 0.95 and 0.99.

Copies of these paragraphs are then changed using rule-based operations. The operations include agreement and word-choice substitutions, verb-form changes, noun-ending changes, adjacent-word swaps, function-word deletion, word duplication and character-level typos. Each altered example receives a score based on the number and assigned severity of the changes. The formula is `0.95 * exp(-1.18 * w / n^0.38)`, clipped to the range 0.06–0.88, where `w` is the weighted error count and `n` is the number of words.

The altered examples (`wiki_synth`) are synthetic text. They are not original Wikipedia passages and should not be attributed to Wikipedia contributors as written.

## Limitations

- The target values are constructed, not human judgements. Their scale reflects the rules chosen for this project.
- DaLAJ examples labelled as erroneous are longer on average than examples labelled correct, which can create a length-related shortcut.
- Some synthetic changes do not make a sentence ungrammatical. Other changes can overlap, so the number of operations used to create an example may differ from the number of visible errors.
- A small number of DaLAJ sentences labelled correct contain errors.
- The test split uses the same construction process as the training data. It is not an independently collected benchmark.
- The dataset does not retain the original Wikipedia article title or ID for each row. Wikipedia attribution is therefore provided for the source dump as a whole.

## Sources and attribution

### DaLAJ-GED-Superlim 2.0

- Creators: Elena Volodina and Yousuf Ali Mohammed.
- Publisher: Språkbanken Text, University of Gothenburg.
- DOI: [10.23695/kxvz-tx42](https://doi.org/10.23695/kxvz-tx42).
- Source license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Accessed through [sprakbanken-se/superlim-2](https://huggingface.co/datasets/sprakbanken-se/superlim-2), configuration `dalaj-ged-superlim`.

The DaLAJ examples in this dataset have been filtered, whitespace-normalized and assigned new target scores. Some sentences have also been combined into paragraphs. These changes are described above.

### Swedish Wikipedia

- Source: Wikipedia contributors, Swedish Wikipedia, accessed through [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), dump `20231101.sv`.
- Wikipedia text is made available under the applicable Creative Commons Attribution-ShareAlike and GNU Free Documentation License terms. See the [Wikimedia dump licensing information](https://dumps.wikimedia.org/legal.html).

The selected paragraphs were filtered and normalized. Some were shortened, and synthetic altered copies were generated from them. The altered copies should be understood as derived examples, not as text written by Wikipedia contributors.

### Dataset license

The dataset is published with the `CC BY-SA 4.0` license metadata. The source materials have their own terms and attribution requirements; users should review the original source licenses and the changes described here before reusing the dataset. DaLAJ-GED-Superlim 2.0 is attributed to its creators and publisher, and Swedish Wikipedia is attributed to its contributors and source dump.
