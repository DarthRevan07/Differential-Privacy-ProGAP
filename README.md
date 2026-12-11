# Differential Privacy for Social Network Analysis

This project studies how to apply differential privacy (DP) to graph neural networks (GNNs) used for node classification in social networks. It implements and evaluates a lightweight Progressive Graph Aggregation Perturbation (ProGAP) approach and compares it with non-private and privacy-preserving baselines.

The complete project report is available in [`21122048_tanmaybakshi_report_pdf.pdf`](./21122048_tanmaybakshi_report_pdf.pdf).

## Premise

Removing names and other identifying attributes from social-network data does not guarantee anonymity. Releasing graph structure can still expose user participation, relationships, or sensitive attributes through attacks such as link stealing, membership inference, and node-attribution inference.

The project therefore asks:

- How can graph learning preserve useful node-classification accuracy?
- How can the participation of a node or edge remain plausible under differential privacy?
- How can multiple rounds of GNN message passing avoid an exponentially growing privacy cost?

Differential privacy formalizes this guarantee: a randomized output should be almost equally likely whether or not one participant or edge is included. The privacy budget, epsilon (`epsilon`), controls the trade-off:

- Smaller `epsilon` values provide stronger privacy but generally more noise.
- Larger `epsilon` values provide weaker privacy and usually improve learnability.
- `epsilon = infinity` represents the non-private setting.

For graph data, the implementation focuses on **edge-level privacy**, where neighboring graphs differ by at most one edge.

## Methodology

### Graph formulation

A graph is represented by:

- an adjacency matrix `A`;
- a node-feature matrix `X`;
- a node-label matrix `Y`;
- train, validation, and test masks.

The task is transductive node classification: labels are predicted for nodes in the same graph used during training. The notebooks use a 75/15/10 train-validation-test split, when not otherwise provided by the dataset.

### Privacy mechanism

The project uses **Aggregation Perturbation**, as used in GAP and ProGAP. During message aggregation, the Normalize-Aggregate-Perturb (NAP) mechanism:

1. normalizes incoming node embeddings;
2. aggregates embeddings from a node's neighborhood;
3. adds calibrated Gaussian noise to the aggregate.

Perturbing every aggregation step allows the privacy guarantee to generalize across an arbitrary number of hops.

### Progressive training

Increasing GNN depth increases the number of privacy-sensitive queries and can rapidly consume the privacy budget. ProGAP addresses this with progressive, K-stage training:

1. train a shallow one-hop submodel;
2. compute and perturb its embeddings;
3. cache the perturbed outputs;
4. reuse them to train progressively deeper submodels;
5. continue until the target number of hops is reached.

Caching perturbed embeddings reduces additional privacy cost and allows the model to retain useful information at each stage.

### Experiments

The notebooks evaluate:

- a feature-only **MLP** baseline, which does not use graph structure;
- a non-private **GraphSAGE** GNN baseline;
- non-private **ProGAP**;
- edge-level private **ProGAP** with `epsilon` values of `0.1`, `0.5`, `1`, `2`, `5`, and `10`.

The datasets include:

- **Facebook**: student friendship networks; the node classification target is student class year;
- **FB-100**: 100 Facebook university networks evaluated together;
- **Reddit**: Reddit posts as nodes and shared commenters as edges; the target is the post's subreddit.

## Results

The recorded notebook runs provide the following test-accuracy snapshots:

| Dataset | Feature-only MLP | GraphSAGE | Non-private ProGAP |
|---|---:|---:|---:|
| Facebook | 50.34% | 76.68% | 80.05% |
| FB-100 | 34.95% | 58.87% | 62.63% |
| Reddit | 82.26% | 99.10% | 98.55% |

The experiments show the expected privacy-utility trade-off:

- Strong perturbation at small `epsilon` values limits learnability.
- Accuracy generally improves as `epsilon` increases.
- At the edge-level private setting, GAP and ProGAP retain substantially more structural information than an MLP baseline.
- Non-private GAP/ProGAP performs comparably to GraphSAGE, while GraphSAGE can have an advantage because of its attention-like aggregation features.

These snapshots and generated accuracy-versus-epsilon plots are qualitative results from the available notebook runs, rather than guarantees of one fixed accuracy across hardware or random seeds.

## Inferences

The main inference is that aggregation perturbation makes graph learning differentially private without discarding the graph signal entirely. Progressive training is important because directly applying noise across increasingly deep message-passing layers consumes the privacy budget too quickly.

The study also identifies a key remaining challenge: highly connected nodes are influential enough that protecting their participation may require substantial noise, potentially reducing accuracy. Future work proposed in the report includes preprocessing graphs by node centrality and applying centrality-aware partitioning or customized perturbation so that high-degree nodes do not dominate the privacy budget.

## Repository contents

- `differential_privacy_fb.ipynb` - Facebook experiments, baselines, NAP/ProGAP implementation, and the epsilon-accuracy plot.
- `differential_privacy_fb100_reddit.ipynb` - FB-100 and Reddit experiments and privacy-utility comparisons.
- `requirements.yaml` - Conda environment dependencies.
- `21122048_tanmaybakshi_report_pdf.pdf` - project report.

## Environment

Create the Conda environment from the repository manifest:

```bash
conda env create -f requirements.yaml
conda activate ProGAP
```

Launch the notebooks:

```bash
jupyter notebook differential_privacy_fb.ipynb
jupyter notebook differential_privacy_fb100_reddit.ipynb
```

The notebooks use PyTorch Geometric, Opacus, AutoDP, PyTorch, and scikit-learn. Some datasets are downloaded automatically and GPU execution is recommended for FB-100 and Reddit.
