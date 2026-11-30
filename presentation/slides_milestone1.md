# WikiCS: Node Classification on a Knowledge Graph
### Slide 1: WikiCS Dataset Specifications

**Title:** What Is in the Dataset?

| Property | WikiCS |
|---|---|
| Nodes | 11,701 Wikipedia CS articles |
| Unique undirected links | 216,123 hyperlinks |
| Node features | 300-dimensional GloVe text embeddings |
| Classes | 10 Computer Science sub-fields |
| Edge homophily | 0.655, or about 65.5% |
| Labels given for training | 580 of 11,701 nodes |
| Labels hidden during training | 11,121 nodes |

**Interpretation:** Each node is an article. Each link identifies an article relationship. Each node feature vector summarizes the article's text.

**Visual recommendation:** Use a three-column infographic: an article icon for nodes, a chain/link icon for edges, and a 300-number vector for node features.

---

### Slide 2: What Are the Nodes and Edges?

**Title:** Meaning of the Graph Elements

- **Node:** One Wikipedia article about a Computer Science topic.
- **Raw edge:** A directed hyperlink from article $u$ to article $v$.
- **Connection:** Two articles are connected when one page contains a hyperlink to the other.
- **Meaning of a link:** It indicates a topical or navigational relationship, but it does not guarantee that both articles have the same class.
- **Edge attributes:** This experiment does not use hyperlink text, edge types, or numeric edge weights. The edge only records which articles are connected.

**Why do we use an undirected graph?**

Wikipedia hyperlinks are naturally directed, but standard message-passing frameworks often treat these as undirected. We add the reverse direction to maximize the flow of contextual information between connected articles during training, allowing nodes to aggregate features from both incoming and outgoing links.

**Visual recommendation:** Show one one-way arrow between Article A and Article B, then show the processed graph with arrows in both directions and a label: "direction ignored for message passing."

---

### Slide 3: What Are the Node Features?

**Title:** Article Text as Numerical Input

- Every node has a feature vector containing **300 numerical values**.
- The vector represents the text/content of one Wikipedia article.
- The feature matrix has shape $X \in \mathbb{R}^{11701 \times 300}$.
- Each row corresponds to one article; each column is a learned semantic coordinate.
- These feature values are inputs, not class labels.

**What is GloVe?**

GloVe stands for **Global Vectors for Word Representation**. The 300-dimensional features are simply averaged pre-trained GloVe word embeddings derived directly from the text of each Wikipedia article. This gives the GNN a numerical summary of the article's semantic content as its initial starting point.

**Visual recommendation:** Show the pipeline `article text -> words -> GloVe vectors -> 300-dimensional node vector`, with a small example using terms such as "neural network," "training," and "classification."

---

### Slide 4: Task Definition

**Title:** Semi-Supervised Node Classification

**Given:**
- the hyperlink graph $G=(V,E)$;
- the node-feature matrix $X$;
- class labels for only some training articles.

**Goal:** Predict the Computer Science sub-field of an article whose label is not provided during training.

- **Input:** Each article's GloVe features plus its graph neighborhood.
- **Output:** One of 10 Computer Science topic classes.
- **Semi-supervised:** Labels are available for a subset of nodes, and the model generalizes to the remaining nodes.
- **Node-level prediction:** We predict a label for each article, not one label for the entire graph.

**Model view:** $\hat{Y}=f_\theta(X,E)$, where $X$ contains article features, $E$ contains hyperlink connections, and $\hat{Y}$ contains predicted article classes.

**Split protocol:** This project uses column 0 of WikiCS's official training and validation masks, together with the dataset's fixed test mask. WikiCS provides 20 official training/validation splits; we select the first one consistently.

**Label availability in this experiment:**
- **580 labels are given to the model for training.**
- **11,121 labels are unknown to the model during training** (11,701 total nodes minus 580 training nodes).
- Among these hidden labels, 1,769 are used for validation and 5,847 for final testing.
- The remaining 3,505 nodes are not included in the active train, validation, or test masks used by this project.

**Visual recommendation:** Draw a graph with some nodes labeled and some nodes hidden. Show the model receiving the graph and features, then coloring the hidden nodes with predicted classes.

---

### Slide 5: WikiCS Classes

**Title:** What Does the Model Predict?

| Class ID | WikiCS category label | Articles |
|---:|---|---:|
| 0 | Computational linguistics | 295 |
| 1 | Databases | 667 |
| 2 | Operating systems | 2,153 |
| 3 | Computer architecture | 1,933 |
| 4 | Computer security | 2,679 |
| 5 | Internet protocols | 780 |
| 6 | Computer file systems | 413 |
| 7 | Distributed computing architecture | 865 |
| 8 | Web technology | 492 |
| 9 | Programming language topics | 1,424 |

The class label is the prediction target. The 300-dimensional GloVe vector is the input feature; it is not the target. Class names and ID ordering follow the official WikiCS metadata.

**Visual recommendation:** Use a horizontal bar chart of the ten class counts, with the class names abbreviated beneath the bars. This immediately shows both the taxonomy and the imbalance.

---

### Slide 6: Why Are Both Features and Edges Necessary?

**Title:** Why Text Alone Cannot Give the Full Picture

Consider an article with a short or ambiguous text description:

- From its **node features alone**, the model sees only the article's own language. Words such as "model," "system," or "network" can occur in several WikiCS categories.
- From its **structural edges**, the model sees which other articles the page is connected to. If it links to articles about databases, query processing, and storage, that neighborhood supplies topic context that the short text may not contain.
- The edges therefore make it possible to use the labels and representations of related articles during message passing. Without edges, the model becomes a feature-only classifier and cannot use the knowledge graph at all.

**Why are edges useful on WikiCS?** The edge homophily is **0.655**: about 65.5% of linked article pairs share a class. This is high enough for neighboring articles to provide useful evidence, but below 1.0, so edges are not a perfect shortcut. The model must combine neighborhood evidence with the article's own features.

**Important distinction:** Edges are not mathematically required for every possible article classifier; an MLP can classify using text alone. They are required for the **graph-based information** that makes a GNN different from an MLP. The task tests whether that additional relational signal improves predictions.

**Explicit answer:** Node features provide semantic evidence about the article itself. Structural edges provide contextual evidence from related articles. WikiCS needs both signals because content can be ambiguous and links can be noisy.

**Visual recommendation:** Show the same ambiguous article classified twice: on the left, text-only evidence leads to two possible classes; on the right, the article's linked neighborhood resolves the ambiguity. End with a third panel combining text and neighborhood evidence into one prediction.

---

### Slide 7: How Do Features Complement the Graph Structure?

**Title:** The Node Tells Us What It Is; the Graph Tells Us Where It Fits

For a target article $v$, a GNN combines two kinds of information:

1. **Self-information:** its feature vector $x_v$, which summarizes the article's own text.
2. **Context:** the feature vectors of neighboring articles $\{x_u : u \in N(v)\}$, selected by the edges.

Conceptually, one message-passing step is:

$$
h_v = \operatorname{Update}\left(x_v,\; \operatorname{Aggregate}\{x_u : u \in N(v)\}\right).
$$

**Concrete example:** Imagine an article about **B-trees**. Its text may mention search, storage, indexing, and files, so text alone could make **Databases** and **Computer file systems** both plausible. If its linked neighborhood contains articles about SQL, query processing, and database indexing, that context supports the database interpretation. If the neighborhood instead contains file allocation and storage-system articles, the same kind of text is interpreted differently.

**Second example: a DNS protocol article**

- **Text features are crucial:** The article repeatedly uses terms such as DNS, domain names, name resolution, records, and recursive queries. This vocabulary strongly identifies **Internet protocols**.
- **Edges alone are ambiguous:** The article may link to web browsers, websites, URLs, servers, and networking pages. Those neighbors span **Web technology** as well as **Internet protocols**.
- **Why the node feature matters:** The article's own wording distinguishes a DNS protocol article from a general web-technology article, even when their hyperlink neighborhoods overlap.

In this case, the graph supplies related context, but the node feature provides the decisive semantic evidence. The two examples show the balance: B-trees benefits from an informative neighborhood, while a DNS article depends more heavily on its own text.

The edges do not magically provide the correct answer, and the model does not simply copy neighboring labels. They select which neighboring representations can be aggregated. The labeled training nodes teach the GNN which combinations of text and neighborhood context tend to correspond to each class.

**Why both are needed:**
- Strong text + weak/sparse neighborhood: the node feature can still carry the prediction.
- Ambiguous text + informative neighborhood: connected articles can supply missing context.
- Noisy neighborhood: retaining $x_v$ prevents unrelated neighbors from completely replacing the article's own evidence.

**Explicit answer:** Node features provide the article's semantic identity. Edges provide the context in which that identity should be interpreted. The features give meaning to the messages; the edges decide where those messages come from.

**Visual recommendation:** Draw a central “B-trees” article with its text vector on the left. Show two alternative neighborhoods on the right: database links and file-system links. In the middle, show the GNN combining the central vector with one neighborhood to produce the class prediction.