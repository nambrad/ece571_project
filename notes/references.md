# References for the report

Add an entry whenever a source is used. Format: what it is, where we use it.

1. A. Geron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 2nd ed.,
   O'Reilly, 2019. Course textbook; page references in LEARNING.md. Used for: chronological
   test sets, scaling, metrics, ridge, random forests, gradient boosting, MLPs, early
   stopping, dropout, He initialization, reusing pretrained layers, PCA/KPCA, autoencoders.

2. L. Grinsztajn, E. Oyallon, G. Varoquaux, "Why do tree-based models still outperform deep
   learning on typical tabular data?", *NeurIPS 2022, Datasets and Benchmarks Track*.
   arXiv:2207.08815. https://arxiv.org/abs/2207.08815
   Used for: Discussion, "trees beat neural networks" (headline finding 7). Their findings:
   on medium-sized tabular data, tree ensembles beat deep models; networks are hurt by
   uninformative features and struggle to learn irregular (non-smooth) functions.

To add when the report is written: the dataset source (NSRDB satellite weather), the
"paper" the course spec asks us to compare against (ask the instructor which one),
scikit-learn, LightGBM, Keras/TensorFlow.
