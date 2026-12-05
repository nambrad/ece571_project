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

3. E. Sauter, M. Mughal, Z. Zhang, "Evaluation of Machine Learning Methods on Large-Scale
   Spatiotemporal Data for Photovoltaic Power Prediction", *Energies* 16(13), 4908, 2023.
   doi:10.3390/en16134908. https://www.mdpi.com/1996-1073/16/13/4908
   THE paper of the spec's Analysis criterion (confirmed with the instructor, Dec 5); source of
   the dataset. Used for: Background, Data (array sizes), Discussion (paper_comparison.md).

4. M. Sengupta et al., "The National Solar Radiation Data Base (NSRDB)", Renewable and
   Sustainable Energy Reviews 89, 51-60, 2018. Weather data source (NREL, 30 min, 4 km).

5. Software: scikit-learn (Pedregosa et al., JMLR 12, 2011), LightGBM (Ke et al., NIPS 2017),
   Keras (Chollet et al., 2015), TensorFlow (Abadi et al., OSDI 2016). All in report/main.tex.
