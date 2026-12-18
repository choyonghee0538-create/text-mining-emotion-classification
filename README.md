# When Does Emotion Classification Need an LLM?

**Confidence-gated hybrid inference for Korean emotion classification**

한양대학교 2026학년도 텍스트마이닝 팀 프로젝트입니다. 한국어 감성 대화의 불안·당황·상처를 분류하고, 전통 머신러닝과 소형 LLM의 성능·라벨 효율·추론 비용을 비교했습니다. 특히 불확실한 입력에만 LLM을 호출하는 적응형 추론 정책을 실험했습니다.

**Hanyang University · Text Mining · Fall 2026 · Team research project**

## 1. Research question

Can a lightweight classifier handle most conversations while a small LLM is selectively invoked for ambiguous inputs?

- **Label efficiency:** How does the amount of labeled training data affect classical ML versus few-shot LLM classification?
- **Failure analysis:** Which errors can an LLM correct, and when does it introduce new errors?
- **Adaptive inference:** Can a score-margin gate balance classification quality, inference latency, and LLM usage?

## 2. Dataset & evaluation design

We used the Korean [AI Hub Emotional Dialogue Corpus (감성 대화 말뭉치)](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=86), focusing on anxiety (불안), embarrassment (당황), and hurt (상처).

| Split | Samples | Purpose |
|---|---:|---|
| Train | 5,000 | Feature and classifier training; few-shot examples |
| Validation | 625 | Classical-model settings and score-margin thresholds |
| Frozen test | 625 | Common evaluation set for all methods |

- Input: concatenated human utterances HS01–HS03; system replies excluded.
- Original labels were compared with blind LLM-generated labels; only agreement cases were retained.
- Class proportions were preserved, and identical first-utterance groups were kept within a single split.
- The final test set contains 208 anxiety, 184 embarrassment, and 233 hurt examples (ID hash `396eaf6383f934eb`).

## 3. Methodology

**Classical ML:** BoW + Naive Bayes, TF-IDF + logistic regression / SVM / random forest / LightGBM, and Word2Vec + logistic regression / LightGBM. The final lightweight model uses character 2–5-gram TF-IDF with LinearSVC (`C=0.5`), selected by validation Macro-F1.

**LLM:** Qwen3.5 4B (Q4_K_M) with Ollama; eight prompting conditions (zero-shot, six few-shot variants, and CoT). The best observed prompt used six training examples and detailed emotion definitions. LLM runs used temperature 0, seed 42, and three repetitions.

**Hybrid:** Compute the difference between the top two SVM decision scores (not calibrated probabilities). Route low-margin inputs to Qwen; retain the SVM answer when the LLM output is invalid.

```mermaid
flowchart TD
    A[Korean dialogue] --> B[Character TF-IDF + LinearSVC]
    B --> C{Top-2 score margin ≤ 0.20008?}
    C -->|No| D[Use SVM prediction]
    C -->|Yes| E[Qwen3.5 4B]
    E --> F{Valid emotion label?}
    F -->|Yes| G[Use LLM prediction]
    F -->|No| D
```

The numerical threshold is the 10th percentile of the validation margins. The choice of 10% versus 20% was informed by test results, so the observed hybrid performance is exploratory.

## 4. Experimental results

### Frozen test set (625 examples)

| Method | Accuracy | Macro-F1 | LLM usage |
|---|---:|---:|---:|
| Morphological TF-IDF + SVM | 89.76% | 0.8984 | 0% |
| Character n-gram TF-IDF + SVM | 91.20% | 0.9120 | 0% |
| Qwen3.5 4B (best observed few-shot + emotion definitions) | 79.41% | 0.7916 | 100% |
| **Selective SVM + Qwen hybrid** | **92.16%** | **0.9212** | **8.32% (52/625)** |

Qwen accuracy and Macro-F1 are three-run averages (as presented in the final presentation). Other rows use the reported test scores. The hybrid called Qwen for 52 cases, corrected 16 errors, introduced 10 new errors, and improved the net correct count from 570 to 576. The paired bootstrap 95% confidence interval for the accuracy difference was **−0.64 to +2.56 percentage points**, including zero.

### Label efficiency

| Training labels | Best classical model Macro-F1 | Representative Qwen Macro-F1 |
|---|---:|---:|
| 50 | 0.5583 | 0.7916 |
| 200 | 0.7272 | 0.7916 |
| 1,000 | 0.8440 | 0.7916 |
| 5,000 | 0.9120 | 0.7916 |

The strongest classical model overtook the representative Qwen between 200 and 1,000 labels. The estimated crossover (~486 labels) is log-interpolated, not a directly measured threshold. Classical features were fit using all 5,000 training texts while the classifier's labeled training subset varied. Qwen used a fixed few-shot prompt.

### Latency and failure analysis

- Character SVM: **2.73 ms/sample** (CPU).
- Qwen standalone: **450.99 ms/sample** (earlier Colab T4 record).
- Hybrid: **38.79 ms/sample** (three end-to-end T4 runs, after model loading).
- On Qwen's first run versus character SVM, 27 cases were correct only with Qwen and 100 only with SVM. This motivated selective rather than universal routing.

Timing records were collected in different sessions and measurement setups; they are indicative, not a controlled speedup comparison.

## 5. Repository structure

| Notebook | Purpose |
|---|---|
| [01_전통모델_평가.ipynb](01_%EC%A0%84%ED%86%B5%EB%AA%A8%EB%8D%B8_%ED%8F%89%EA%B0%80.ipynb) | Data reconstruction, text preprocessing, classical baselines, learning curves, character SVM |
| [02_LLM_평가와_성능비교.ipynb](02_LLM_%ED%8F%89%EA%B0%80%EC%99%80_%EC%84%B1%EB%8A%A5%EB%B9%84%EA%B5%90.ipynb) | Qwen prompting experiments, evaluation, comparative tables |
| [03_실패사례_교차분석과_하이브리드_제출용.ipynb](03_%EC%8B%A4%ED%8C%A8%EC%82%AC%EB%A1%80_%EA%B5%90%EC%B0%A8%EB%B6%84%EC%84%9D%EA%B3%BC_%ED%95%98%EC%9D%B4%EB%B8%8C%EB%A6%AC%EB%93%9C_%EC%A0%9C%EC%B6%9C%EC%9A%A9.ipynb) | Paired failure analysis, routing policy, end-to-end benchmark |

## 6. Reproduction

The notebooks include stored aggregate results and implementation code. Full reproduction requires separately authorized input data and per-dialogue experiment artifacts, which are not distributed as standalone datasets in this repository.

1. Obtain the original AI Hub Training and Validation JSON files under the applicable data-use terms.
2. Run notebook 01 in a permitted environment (Python 3.10+, Java/JDK, scikit-learn, KoNLPy, Gensim, LightGBM). Set `AIHUB_DIR` if needed. Notebook 01 reconstructs the splits using recorded label-match decisions and checks hashes.
3. Notebook 02 requires `LLM 평가 데이터.csv` aligned to the frozen IDs, Ollama 0.40.19 and Qwen3.5 4B Q4_K_M (model digest `d8b0f5e9760c`). Original inference used a Colab T4 runtime.
4. Notebook 03 requires the five input artifacts listed in its first section, including traditional and LLM prediction archives and SVM margins. Specify `DATA_ROOT`. For an optional live benchmark, follow the T4 instructions in section 4.

Consult AI Hub's data-use conditions before transferring dialogue data to cloud environments or sharing source texts, predictions, or derived records. Do not assume that public access to this repository grants rights to the underlying data.

## 7. Limitations & future work

- Agreement-filtered samples may favor clearer emotion expressions. Results cannot be generalized to all conversations or emotion categories.
- Some prompt, LLM-model and routing-budget choices were informed by test analysis; the character-SVM candidate was also added after error analysis. These are exploratory comparisons, not independent confirmation of superiority.
- The hybrid's gain over the character SVM was not statistically conclusive. Validate all design choices on a development set and evaluate once on a fresh held-out set.
- Future work: calibrate uncertainty, compare latency and compute under the same environment, and study selective inference for resource-constrained edge AI.

## 8. Contribution

This work was conducted collaboratively as a university course project, not a peer-reviewed publication.

**Cho Yonghee (조용희):** Classical-model evaluation, failure-case cross-analysis, selective SVM–LLM hybrid design and evaluation, and final presentation.

**Technologies:** Python · scikit-learn · TF-IDF · LinearSVC · KoNLPy · Word2Vec · Qwen3.5 · Ollama · Jupyter / Google Colab

## Acknowledgment

This study uses data from the AI Hub Emotional Dialogue Corpus, provided through the National Information Society Agency (NIA)'s AI training-data program. We acknowledge the course instructor and project teammates.
