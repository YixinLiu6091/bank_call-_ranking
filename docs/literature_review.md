# Literature Review (Step 1)

*Draft for the "Considers Prior Work" section of the final report. Each entry states
what the paper did, what we take from it, and how this project differs.*

## 1. Bank telemarketing prediction

**Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001**

The paper behind our dataset. The authors worked with a Portuguese retail bank's
telemarketing records from 2008 to 2013 (so including the financial crisis), started
from about 150 client, product and socio-economic features, and used semi-automatic
feature selection on data before July 2012 to keep 22 of them. They compared logistic
regression, decision trees, a neural network and an SVM, scored with AUC and the area
under the cumulative LIFT curve (ALIFT), and evaluated on the most recent contacts
rather than a random split. The neural network did best, and sensitivity analysis
pointed to the Euribor rate and call direction among the key attributes.

*What we take:* (i) evaluate forward in time, not with random splits; (ii) lift-style
metrics are the natural language for campaign managers; (iii) macro-economic context
(Euribor, employment) matters, which motivates our economic-context experiment.

*How we differ:* the public UCI file (`bank-additional-full.csv`) is a reduced version:
41,188 contacts from May 2008 to November 2010 with 20 inputs, so results are not
directly comparable to the paper. We explicitly exclude `duration` (known only after
the call; the UCI documentation itself warns it should be dropped for a realistic
model), we evaluate with a fixed calling budget (Precision@10%, Lift@10%) instead of
whole-curve AUC, and we test modern tabular deep learning (FT-Transformer) which did
not exist in 2014.

## 2. Direct marketing and lift analysis

**Ling, C. X., & Li, C. (1998). Data mining for direct marketing: Problems and solutions. In *Proceedings of the 4th International Conference on Knowledge Discovery and Data Mining (KDD-98)*, 73–79.**

A classic statement of the direct-marketing problem: identify likely buyers so that a
limited contact budget is spent on them. It discusses the practical problems that
appear in this setting, notably extreme class imbalance (few responders) and the fact
that plain accuracy is meaningless, and it argues for ranking customers and evaluating
with lift rather than classification accuracy.

*What we take:* framing the task as **ranking under a budget**, and using lift / gains
curves. Our Precision@10% metric is the "top decile" version of this idea.

**Piatetsky-Shapiro, G., & Masand, B. (1999). Estimating campaign benefits and modeling lift. In *Proceedings of KDD-99*, 185–193.** *(optional extra)*

Gives empirical rules of thumb for how much lift a good model achieves as a function of
the target frequency, and formulas linking the lift curve to expected campaign profit.
Useful for the "Business Application" step (Step 10) when translating lift into calls
saved.

## 3. Deep learning for tabular data

**Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *Advances in Neural Information Processing Systems 34 (NeurIPS 2021)*. arXiv:2106.11959.**

Reviews the main families of tabular deep learning models and compares them under the
same tuning protocol. It proposes two baselines: a ResNet-style MLP and the
**FT-Transformer**, which turns every feature (numerical and categorical) into a token
embedding and applies Transformer layers over the features. FT-Transformer is the best
deep model on most of their tasks, but the comparison with gradient-boosted trees
(GBDT) shows no universally superior family.

*What we take:* the FT-Transformer architecture for Step 7, the advice to compare
against a well-tuned MLP and a GBDT under the same tuning budget, and the reference
implementation (github.com/yandex-research/rtdl).

**Huang, X., Khetan, A., Cvitkovic, M., & Karnin, Z. (2020). TabTransformer: Tabular data modeling using contextual embeddings. arXiv:2012.06678.**

Applies Transformer layers only to the embeddings of **categorical** features, so each
category's representation depends on the other categories in the row ("contextual
embeddings"); numerical features are concatenated afterwards and passed to an MLP. Across
15 public datasets it beats earlier deep tabular models and roughly matches tree
ensembles, and the learned embeddings are robust to missing/noisy features.

*What we take:* our data is mostly categorical (job, marital, education, contact,
poutcome, month, day_of_week, plus three default/housing/loan flags that contain an
"unknown" level), so contextual categorical embeddings are a reasonable inductive bias.
FT-Transformer generalises this idea by also tokenising numerical features; we use
TabTransformer as the motivation and FT-Transformer as the implementation.

## 4. Counter-evidence: when deep learning is *not* better

**Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *NeurIPS 2022, Datasets and Benchmarks Track*. arXiv:2207.08815.**

A benchmark of 45 tabular datasets with careful hyperparameter search shows tree-based
models (XGBoost, Random Forests) remain state of the art on medium-sized (~10K samples)
tabular data. The authors attribute this to inductive biases: neural networks struggle
with uninformative features, with irregular target functions, and are not invariant to
rotations of the data.

**Shwartz-Ziv, R., & Armon, A. (2022). Tabular data: Deep learning is not all you need. *Information Fusion*, 81, 84–90. https://doi.org/10.1016/j.inffus.2021.11.011**

Re-evaluates several deep tabular models (TabNet, NODE, DNF-Net, 1D-CNN) on datasets
including those from the original papers and finds XGBoost generally better and much
cheaper to tune; an ensemble of deep models and XGBoost beats XGBoost alone.

*What we take:* these two papers are why our evaluation must include a **gradient-boosted
tree baseline** (e.g. scikit-learn `HistGradientBoostingClassifier`), not only logistic
regression. If FT-Transformer does not beat it, that is a legitimate, reportable finding
— and an ensemble (FT-Transformer + GBDT) is a principled extension.

## 5. Research gap and research questions

The three strands above leave a specific question open *for this project's setting*. This is
framed as what this project tests, not as a claim that no one has studied related problems.

- Bank-telemarketing work (Moro et al., 2014) predates modern tabular deep learning and used a
  richer private dataset and whole-curve metrics (AUC, ALIFT).
- Tabular deep learning papers (Huang et al., 2020; Gorishniy et al., 2021) and the benchmarks that
  question them (Grinsztajn et al., 2022; Shwartz-Ziv & Armon, 2022) mostly use random or fixed
  splits and accuracy/AUC-type metrics, without a "known before the call" constraint and without a
  strong shift between training and deployment periods.
- Direct-marketing work (Ling & Li, 1998) frames the task as ranking under a contact budget, but
  with the models of its time.

**Gap addressed here:** on the public UCI data, with only information available before the call,
trained on earlier months and evaluated on later months whose base rate is very different, does a
modern tabular deep learning model (FT-Transformer) rank customers better *within a fixed calling
budget* than logistic regression, an MLP and gradient-boosted trees?

Research questions:
- **RQ1 (model):** Does FT-Transformer improve Precision@10% / Lift@10% over logistic regression,
  gradient-boosted trees and an MLP on later months?
- **RQ2 (robustness):** Is the ranking of models stable across time periods (rolling-origin
  evaluation), given the large change in base rate?
- **RQ3 (information):** How much of the ranking performance comes from the economic context rather
  than from customer and campaign attributes, and how does it change when economic data is
  restricted to what was already published at call time?

## 6. Positioning statement (draft for the report)

> Prior work on this problem (Moro et al., 2014) showed that a neural network can rank
> telemarketing contacts well, but used a richer private dataset, whole-curve metrics, and
> models from before the recent wave of tabular deep learning. Recent tabular deep learning
> research proposes attention-based architectures (TabTransformer, FT-Transformer), while
> large benchmarks (Grinsztajn et al., 2022; Shwartz-Ziv & Armon, 2022) caution that tree
> ensembles often remain stronger on medium-sized tables. This project tests whether
> FT-Transformer improves **budget-constrained call prioritization** on the public UCI data
> when trained on earlier months and evaluated on later months, excludes post-call
> information, compares against logistic regression *and* gradient-boosted trees, and
> examines how much of the signal comes from the macro-economic regime rather than from
> the customer.

## Suggested additional reading (if time allows)

- Arik, S. Ö., & Pfister, T. (2021). TabNet: Attentive interpretable tabular learning. *AAAI*. arXiv:1908.07442.
- Borisov, V., et al. (2022). Deep neural networks and tabular data: A survey. *IEEE TNNLS*.
- Davis, J., & Goadrich, M. (2006). The relationship between Precision-Recall and ROC curves. *ICML* — supports precision-recall based evaluation (here: average precision) for imbalanced data.
