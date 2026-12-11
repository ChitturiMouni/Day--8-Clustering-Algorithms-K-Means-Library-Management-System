# Trade-offs and Security

- K-Means is efficient and accessible, but requires a chosen range of `k`, scaling, and sensitivity checks.
- Silhouette score measures geometric separation, not customer value or service quality.
- Outliers can pull centroids; inspect distributions and consider robust preprocessing where justified.
- A fixed random seed improves reproducibility but does not guarantee identical results across every library version.
- Synthetic data is not representative evidence about real library members.
- Minimize personal data: use pseudonymous IDs and only approved behavioral features.
- Restrict access to source files and reports. Do not commit private datasets, `.env`, or credentials.
- Validate data before fitting and review outputs before operational use.
