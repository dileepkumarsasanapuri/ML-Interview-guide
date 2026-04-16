// ===================================================================
// ML Interview Guide - Complete Application Logic
// ===================================================================

// ===== DATA: All ML Algorithms =====
const algorithms = [
  // ─── SUPERVISED: REGRESSION ───
  {
    id: 'linear-regression',
    name: 'Linear Regression',
    category: 'supervised',
    type: 'Regression',
    badge: 'badge-blue',
    dot: '#3b82f6',
    typeTag: 'tag-supervised',
    info: {
      'Type': 'Supervised – Regression',
      'Complexity': 'O(n·d²)',
      'Use Case': 'Predicting continuous values',
      'Assumptions': 'Linearity, Independence, Normality'
    },
    theory: `Linear Regression models the relationship between a dependent variable y and one or more independent variables X by fitting a linear equation. It minimizes the <b>Sum of Squared Residuals (SSR)</b> to find the best-fit line.`,
    formula: 'ŷ = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ',
    costFormula: 'J(β) = (1/2m) Σᵢ (ŷᵢ − yᵢ)²',
    points: [
      'β₀ is the intercept (bias), βᵢ are the coefficients (weights)',
      'Uses Ordinary Least Squares (OLS) or Gradient Descent to optimize',
      'Closed-form solution: β = (XᵀX)⁻¹Xᵀy (Normal Equation)',
      'Assumes no multicollinearity among independent variables',
      'Regularized versions: Ridge (L2), Lasso (L1), ElasticNet (L1+L2)'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">LinearRegressionManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">lr</span>=<span class="num">0.01</span>, <span class="param">n_iters</span>=<span class="num">1000</span>):
        <span class="self">self</span>.lr = lr
        <span class="self">self</span>.n_iters = n_iters
        <span class="self">self</span>.weights = <span class="none">None</span>
        <span class="self">self</span>.bias = <span class="none">None</span>

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        n_samples, n_features = X.shape
        <span class="self">self</span>.weights = np.zeros(n_features)
        <span class="self">self</span>.bias = <span class="num">0</span>

        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_iters):
            y_pred = np.dot(X, <span class="self">self</span>.weights) + <span class="self">self</span>.bias

            <span class="cm"># Gradients</span>
            dw = (<span class="num">1</span> / n_samples) * np.dot(X.T, (y_pred - y))
            db = (<span class="num">1</span> / n_samples) * np.sum(y_pred - y)

            <span class="cm"># Update parameters</span>
            <span class="self">self</span>.weights -= <span class="self">self</span>.lr * dw
            <span class="self">self</span>.bias -= <span class="self">self</span>.lr * db

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="kw">return</span> np.dot(X, <span class="self">self</span>.weights) + <span class="self">self</span>.bias

<span class="cm"># --- Normal Equation (Closed-Form) ---</span>
<span class="kw">class</span> <span class="cls">LinearRegressionNormal</span>:
    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        <span class="cm"># Add bias column of ones</span>
        X_b = np.c_[np.ones((X.shape[<span class="num">0</span>], <span class="num">1</span>)), X]
        <span class="cm"># β = (XᵀX)⁻¹Xᵀy</span>
        <span class="self">self</span>.theta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        X_b = np.c_[np.ones((X.shape[<span class="num">0</span>], <span class="num">1</span>)), X]
        <span class="kw">return</span> X_b @ <span class="self">self</span>.theta`,
    libraryCode: `<span class="imp">from</span> sklearn.linear_model <span class="imp">import</span> LinearRegression
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> mean_squared_error, r2_score
<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="cm"># Generate sample data</span>
np.random.seed(<span class="num">42</span>)
X = <span class="num">2</span> * np.random.rand(<span class="num">100</span>, <span class="num">1</span>)
y = <span class="num">4</span> + <span class="num">3</span> * X[:, <span class="num">0</span>] + np.random.randn(<span class="num">100</span>)

<span class="cm"># Split data</span>
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=<span class="num">0.2</span>)

<span class="cm"># Train model</span>
model = LinearRegression()
model.fit(X_train, y_train)

<span class="cm"># Predict & Evaluate</span>
y_pred = model.predict(X_test)
<span class="builtin">print</span>(<span class="str">f"Coefficients: {model.coef_}"</span>)
<span class="builtin">print</span>(<span class="str">f"Intercept: {model.intercept_:.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"MSE: {mean_squared_error(y_test, y_pred):.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"R² Score: {r2_score(y_test, y_pred):.4f}"</span>)`
  },
  {
    id: 'polynomial-regression',
    name: 'Polynomial Regression',
    category: 'supervised',
    type: 'Regression',
    badge: 'badge-blue',
    dot: '#3b82f6',
    typeTag: 'tag-supervised',
    info: {
      'Type': 'Supervised – Regression',
      'Complexity': 'O(n·d²)',
      'Use Case': 'Non-linear relationships',
      'Key Param': 'Degree of polynomial'
    },
    theory: 'Polynomial Regression extends linear regression by adding polynomial features (x², x³, ...) to capture non-linear relationships. It\'s still "linear" in terms of coefficients but models curves by transforming features.',
    formula: 'ŷ = β₀ + β₁x + β₂x² + β₃x³ + ... + βₙxⁿ',
    points: [
      'Higher degree → more flexible but risk of overfitting',
      'Use cross-validation to find optimal degree',
      'Always scale features when using high-degree polynomials',
      'Regularization (Ridge/Lasso) helps prevent overfitting'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">PolynomialRegressionManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">degree</span>=<span class="num">2</span>, <span class="param">lr</span>=<span class="num">0.01</span>, <span class="param">n_iters</span>=<span class="num">1000</span>):
        <span class="self">self</span>.degree = degree
        <span class="self">self</span>.lr = lr
        <span class="self">self</span>.n_iters = n_iters

    <span class="kw">def</span> <span class="fn">_transform</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="cm"># Create polynomial features [x, x², x³, ...]</span>
        X_poly = np.column_stack([X ** i <span class="kw">for</span> i <span class="kw">in</span> <span class="builtin">range</span>(<span class="num">1</span>, <span class="self">self</span>.degree + <span class="num">1</span>)])
        <span class="kw">return</span> X_poly

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        X_poly = <span class="self">self</span>._transform(X)
        n_samples, n_features = X_poly.shape
        <span class="self">self</span>.weights = np.zeros(n_features)
        <span class="self">self</span>.bias = <span class="num">0</span>

        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_iters):
            y_pred = np.dot(X_poly, <span class="self">self</span>.weights) + <span class="self">self</span>.bias
            dw = (<span class="num">1</span> / n_samples) * np.dot(X_poly.T, (y_pred - y))
            db = (<span class="num">1</span> / n_samples) * np.sum(y_pred - y)
            <span class="self">self</span>.weights -= <span class="self">self</span>.lr * dw
            <span class="self">self</span>.bias -= <span class="self">self</span>.lr * db

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        X_poly = <span class="self">self</span>._transform(X)
        <span class="kw">return</span> np.dot(X_poly, <span class="self">self</span>.weights) + <span class="self">self</span>.bias`,
    libraryCode: `<span class="imp">from</span> sklearn.preprocessing <span class="imp">import</span> PolynomialFeatures
<span class="imp">from</span> sklearn.linear_model <span class="imp">import</span> LinearRegression
<span class="imp">from</span> sklearn.pipeline <span class="imp">import</span> make_pipeline
<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="cm"># Sample non-linear data</span>
X = np.sort(<span class="num">5</span> * np.random.rand(<span class="num">80</span>, <span class="num">1</span>), axis=<span class="num">0</span>)
y = np.sin(X).ravel() + np.random.randn(<span class="num">80</span>) * <span class="num">0.1</span>

<span class="cm"># Create pipeline: PolynomialFeatures → LinearRegression</span>
degree = <span class="num">4</span>
model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
model.fit(X, y)

y_pred = model.predict(X)
<span class="builtin">print</span>(<span class="str">f"Polynomial Degree: {degree}"</span>)
<span class="builtin">print</span>(<span class="str">f"R² Score: {model.score(X, y):.4f}"</span>)`
  },
  {
    id: 'ridge-lasso',
    name: 'Ridge & Lasso Regression',
    category: 'supervised',
    type: 'Regression',
    badge: 'badge-blue',
    dot: '#3b82f6',
    typeTag: 'tag-supervised',
    info: {
      'Type': 'Supervised – Regression',
      'Ridge (L2)': 'Shrinks coefficients',
      'Lasso (L1)': 'Feature selection (sparse)',
      'ElasticNet': 'L1 + L2 combined'
    },
    theory: 'Regularized regression adds a penalty term to the cost function to prevent overfitting. <b>Ridge</b> (L2) shrinks all coefficients towards zero. <b>Lasso</b> (L1) can drive coefficients exactly to zero, performing feature selection. <b>ElasticNet</b> combines both.',
    formula: 'Ridge: J = MSE + α Σ βᵢ²  |  Lasso: J = MSE + α Σ |βᵢ|',
    points: [
      'Ridge: Good when many features contribute; never eliminates features',
      'Lasso: Produces sparse models; great for feature selection',
      'ElasticNet: r × L1 + (1-r) × L2 — best of both worlds',
      'α (lambda) controls regularization strength — use CV to tune',
      'Always standardize features before applying regularization'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">RidgeRegressionManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">alpha</span>=<span class="num">1.0</span>, <span class="param">lr</span>=<span class="num">0.01</span>, <span class="param">n_iters</span>=<span class="num">1000</span>):
        <span class="self">self</span>.alpha = alpha
        <span class="self">self</span>.lr = lr
        <span class="self">self</span>.n_iters = n_iters

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        n_samples, n_features = X.shape
        <span class="self">self</span>.weights = np.zeros(n_features)
        <span class="self">self</span>.bias = <span class="num">0</span>

        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_iters):
            y_pred = X @ <span class="self">self</span>.weights + <span class="self">self</span>.bias
            <span class="cm"># L2 Regularized gradients</span>
            dw = (<span class="num">1</span>/n_samples) * (X.T @ (y_pred - y) + <span class="self">self</span>.alpha * <span class="self">self</span>.weights)
            db = (<span class="num">1</span>/n_samples) * np.sum(y_pred - y)
            <span class="self">self</span>.weights -= <span class="self">self</span>.lr * dw
            <span class="self">self</span>.bias -= <span class="self">self</span>.lr * db

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="kw">return</span> X @ <span class="self">self</span>.weights + <span class="self">self</span>.bias

<span class="kw">class</span> <span class="cls">LassoRegressionManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">alpha</span>=<span class="num">1.0</span>, <span class="param">lr</span>=<span class="num">0.01</span>, <span class="param">n_iters</span>=<span class="num">1000</span>):
        <span class="self">self</span>.alpha = alpha
        <span class="self">self</span>.lr = lr
        <span class="self">self</span>.n_iters = n_iters

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        n_samples, n_features = X.shape
        <span class="self">self</span>.weights = np.zeros(n_features)
        <span class="self">self</span>.bias = <span class="num">0</span>

        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_iters):
            y_pred = X @ <span class="self">self</span>.weights + <span class="self">self</span>.bias
            <span class="cm"># L1 Regularized gradients (subgradient)</span>
            dw = (<span class="num">1</span>/n_samples) * (X.T @ (y_pred - y) + <span class="self">self</span>.alpha * np.sign(<span class="self">self</span>.weights))
            db = (<span class="num">1</span>/n_samples) * np.sum(y_pred - y)
            <span class="self">self</span>.weights -= <span class="self">self</span>.lr * dw
            <span class="self">self</span>.bias -= <span class="self">self</span>.lr * db

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="kw">return</span> X @ <span class="self">self</span>.weights + <span class="self">self</span>.bias`,
    libraryCode: `<span class="imp">from</span> sklearn.linear_model <span class="imp">import</span> Ridge, Lasso, ElasticNet
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.preprocessing <span class="imp">import</span> StandardScaler
<span class="imp">import</span> numpy <span class="imp">as</span> np

X = np.random.randn(<span class="num">100</span>, <span class="num">5</span>)
y = <span class="num">3</span>*X[:,<span class="num">0</span>] + <span class="num">2</span>*X[:,<span class="num">1</span>] - X[:,<span class="num">2</span>] + np.random.randn(<span class="num">100</span>)*<span class="num">0.5</span>
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=<span class="num">0.2</span>)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

<span class="cm"># Ridge Regression</span>
ridge = Ridge(alpha=<span class="num">1.0</span>)
ridge.fit(X_train_s, y_train)
<span class="builtin">print</span>(<span class="str">f"Ridge R²: {ridge.score(X_test_s, y_test):.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"Ridge Coefs: {ridge.coef_}"</span>)

<span class="cm"># Lasso Regression</span>
lasso = Lasso(alpha=<span class="num">0.1</span>)
lasso.fit(X_train_s, y_train)
<span class="builtin">print</span>(<span class="str">f"Lasso R²: {lasso.score(X_test_s, y_test):.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"Lasso Coefs: {lasso.coef_}"</span>)  <span class="cm"># Some may be exactly 0</span>

<span class="cm"># ElasticNet</span>
enet = ElasticNet(alpha=<span class="num">0.1</span>, l1_ratio=<span class="num">0.5</span>)
enet.fit(X_train_s, y_train)
<span class="builtin">print</span>(<span class="str">f"ElasticNet R²: {enet.score(X_test_s, y_test):.4f}"</span>)`
  },

  // ─── SUPERVISED: CLASSIFICATION ───
  {
    id: 'logistic-regression',
    name: 'Logistic Regression',
    category: 'supervised',
    type: 'Classification',
    badge: 'badge-purple',
    dot: '#8b5cf6',
    typeTag: 'tag-supervised',
    info: {
      'Type': 'Supervised – Classification',
      'Complexity': 'O(n·d)',
      'Output': 'Probability [0, 1]',
      'Decision Boundary': 'Linear'
    },
    theory: 'Logistic Regression uses the <b>Sigmoid function</b> to map linear output to a probability between 0 and 1. Despite its name, it\'s a classification algorithm. It optimizes the <b>Binary Cross-Entropy (Log Loss)</b> using gradient descent.',
    formula: 'σ(z) = 1 / (1 + e⁻ᶻ)  where z = Xβ + b',
    costFormula: 'J = -(1/m) Σ [yᵢ log(ŷᵢ) + (1-yᵢ) log(1-ŷᵢ)]',
    points: [
      'Outputs probabilities, threshold (usually 0.5) determines class',
      'Assumes linear decision boundary between classes',
      'Can be extended to multi-class via One-vs-Rest (OvR) or Softmax',
      'Regularization (C parameter in sklearn) prevents overfitting',
      'Works well when features are roughly linearly separable'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">LogisticRegressionManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">lr</span>=<span class="num">0.01</span>, <span class="param">n_iters</span>=<span class="num">1000</span>):
        <span class="self">self</span>.lr = lr
        <span class="self">self</span>.n_iters = n_iters

    <span class="kw">def</span> <span class="fn">_sigmoid</span>(<span class="self">self</span>, <span class="param">z</span>):
        <span class="kw">return</span> <span class="num">1</span> / (<span class="num">1</span> + np.exp(-np.clip(z, -<span class="num">500</span>, <span class="num">500</span>)))

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        n_samples, n_features = X.shape
        <span class="self">self</span>.weights = np.zeros(n_features)
        <span class="self">self</span>.bias = <span class="num">0</span>

        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_iters):
            z = X @ <span class="self">self</span>.weights + <span class="self">self</span>.bias
            y_pred = <span class="self">self</span>._sigmoid(z)

            <span class="cm"># Gradients (same form as linear regression!)</span>
            dw = (<span class="num">1</span> / n_samples) * (X.T @ (y_pred - y))
            db = (<span class="num">1</span> / n_samples) * np.sum(y_pred - y)

            <span class="self">self</span>.weights -= <span class="self">self</span>.lr * dw
            <span class="self">self</span>.bias -= <span class="self">self</span>.lr * db

    <span class="kw">def</span> <span class="fn">predict_proba</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="kw">return</span> <span class="self">self</span>._sigmoid(X @ <span class="self">self</span>.weights + <span class="self">self</span>.bias)

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">threshold</span>=<span class="num">0.5</span>):
        <span class="kw">return</span> (<span class="self">self</span>.predict_proba(X) >= threshold).astype(<span class="builtin">int</span>)`,
    libraryCode: `<span class="imp">from</span> sklearn.linear_model <span class="imp">import</span> LogisticRegression
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_breast_cancer
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> accuracy_score, classification_report

<span class="cm"># Load dataset</span>
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=<span class="num">0.2</span>, random_state=<span class="num">42</span>
)

<span class="cm"># Train model</span>
model = LogisticRegression(max_iter=<span class="num">10000</span>, C=<span class="num">1.0</span>)
model.fit(X_train, y_train)

<span class="cm"># Evaluate</span>
y_pred = model.predict(X_test)
<span class="builtin">print</span>(<span class="str">f"Accuracy: {accuracy_score(y_test, y_pred):.4f}"</span>)
<span class="builtin">print</span>(classification_report(y_test, y_pred))`
  },
  {
    id: 'decision-tree',
    name: 'Decision Tree',
    category: 'supervised',
    type: 'Both',
    badge: 'badge-green',
    dot: '#10b981',
    typeTag: 'tag-supervised',
    info: {
      'Type': 'Classification & Regression',
      'Splitting': 'Gini / Entropy / MSE',
      'Interpretability': 'Very High',
      'Prone to': 'Overfitting'
    },
    theory: 'Decision Trees recursively split data based on feature thresholds to create a tree-like model. For classification, it uses <b>Gini Impurity</b> or <b>Information Gain (Entropy)</b>. For regression, it minimizes <b>MSE</b> within each leaf.',
    formula: 'Gini = 1 − Σ pᵢ²  |  Entropy = −Σ pᵢ log₂(pᵢ)',
    points: [
      'Non-parametric: no assumptions about data distribution',
      'Handles both numerical and categorical features',
      'Feature importance is built-in',
      'Prone to overfitting → use pruning (max_depth, min_samples)',
      'Greedy algorithm: locally optimal splits ≠ globally optimal tree',
      'Basis for ensemble methods (Random Forest, Gradient Boosting)'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np
<span class="imp">from</span> collections <span class="imp">import</span> Counter

<span class="kw">class</span> <span class="cls">Node</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">feature</span>=<span class="none">None</span>, <span class="param">threshold</span>=<span class="none">None</span>,
                 <span class="param">left</span>=<span class="none">None</span>, <span class="param">right</span>=<span class="none">None</span>, <span class="param">value</span>=<span class="none">None</span>):
        <span class="self">self</span>.feature = feature
        <span class="self">self</span>.threshold = threshold
        <span class="self">self</span>.left = left
        <span class="self">self</span>.right = right
        <span class="self">self</span>.value = value  <span class="cm"># Leaf value (class label)</span>

<span class="kw">class</span> <span class="cls">DecisionTreeManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">max_depth</span>=<span class="num">10</span>, <span class="param">min_samples</span>=<span class="num">2</span>):
        <span class="self">self</span>.max_depth = max_depth
        <span class="self">self</span>.min_samples = min_samples
        <span class="self">self</span>.root = <span class="none">None</span>

    <span class="kw">def</span> <span class="fn">_gini</span>(<span class="self">self</span>, <span class="param">y</span>):
        counts = np.bincount(y)
        probs = counts / <span class="builtin">len</span>(y)
        <span class="kw">return</span> <span class="num">1</span> - np.sum(probs ** <span class="num">2</span>)

    <span class="kw">def</span> <span class="fn">_best_split</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        best_gain = -<span class="num">1</span>
        best_feat, best_thresh = <span class="none">None</span>, <span class="none">None</span>
        parent_gini = <span class="self">self</span>._gini(y)

        <span class="kw">for</span> feat_idx <span class="kw">in</span> <span class="builtin">range</span>(X.shape[<span class="num">1</span>]):
            thresholds = np.unique(X[:, feat_idx])
            <span class="kw">for</span> thresh <span class="kw">in</span> thresholds:
                left_mask = X[:, feat_idx] <= thresh
                <span class="kw">if</span> np.sum(left_mask) == <span class="num">0</span> <span class="kw">or</span> np.sum(~left_mask) == <span class="num">0</span>:
                    <span class="kw">continue</span>
                <span class="cm"># Weighted Gini of children</span>
                n = <span class="builtin">len</span>(y)
                n_l, n_r = np.sum(left_mask), np.sum(~left_mask)
                g_l = <span class="self">self</span>._gini(y[left_mask])
                g_r = <span class="self">self</span>._gini(y[~left_mask])
                gain = parent_gini - (n_l/n)*g_l - (n_r/n)*g_r
                <span class="kw">if</span> gain > best_gain:
                    best_gain = gain
                    best_feat = feat_idx
                    best_thresh = thresh
        <span class="kw">return</span> best_feat, best_thresh

    <span class="kw">def</span> <span class="fn">_build</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>, <span class="param">depth</span>=<span class="num">0</span>):
        <span class="kw">if</span> depth >= <span class="self">self</span>.max_depth <span class="kw">or</span> <span class="builtin">len</span>(np.unique(y)) == <span class="num">1</span> \\
           <span class="kw">or</span> <span class="builtin">len</span>(y) < <span class="self">self</span>.min_samples:
            <span class="kw">return</span> Node(value=Counter(y).most_common(<span class="num">1</span>)[<span class="num">0</span>][<span class="num">0</span>])
        feat, thresh = <span class="self">self</span>._best_split(X, y)
        <span class="kw">if</span> feat <span class="kw">is</span> <span class="none">None</span>:
            <span class="kw">return</span> Node(value=Counter(y).most_common(<span class="num">1</span>)[<span class="num">0</span>][<span class="num">0</span>])
        left_mask = X[:, feat] <= thresh
        left = <span class="self">self</span>._build(X[left_mask], y[left_mask], depth+<span class="num">1</span>)
        right = <span class="self">self</span>._build(X[~left_mask], y[~left_mask], depth+<span class="num">1</span>)
        <span class="kw">return</span> Node(feature=feat, threshold=thresh, left=left, right=right)

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        <span class="self">self</span>.root = <span class="self">self</span>._build(X, y)

    <span class="kw">def</span> <span class="fn">_traverse</span>(<span class="self">self</span>, <span class="param">x</span>, <span class="param">node</span>):
        <span class="kw">if</span> node.value <span class="kw">is not</span> <span class="none">None</span>:
            <span class="kw">return</span> node.value
        <span class="kw">if</span> x[node.feature] <= node.threshold:
            <span class="kw">return</span> <span class="self">self</span>._traverse(x, node.left)
        <span class="kw">return</span> <span class="self">self</span>._traverse(x, node.right)

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="kw">return</span> np.array([<span class="self">self</span>._traverse(x, <span class="self">self</span>.root) <span class="kw">for</span> x <span class="kw">in</span> X])`,
    libraryCode: `<span class="imp">from</span> sklearn.tree <span class="imp">import</span> DecisionTreeClassifier, DecisionTreeRegressor
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_iris
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> accuracy_score

<span class="cm"># Classification</span>
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=<span class="num">0.2</span>, random_state=<span class="num">42</span>
)

clf = DecisionTreeClassifier(
    max_depth=<span class="num">5</span>,
    min_samples_split=<span class="num">5</span>,
    criterion=<span class="str">'gini'</span>  <span class="cm"># or 'entropy'</span>
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
<span class="builtin">print</span>(<span class="str">f"Accuracy: {accuracy_score(y_test, y_pred):.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"Feature Importances: {clf.feature_importances_}"</span>)

<span class="cm"># Regression</span>
<span class="cm"># reg = DecisionTreeRegressor(max_depth=5)</span>
<span class="cm"># reg.fit(X_train, y_train)</span>`
  },
  {
    id: 'random-forest',
    name: 'Random Forest',
    category: 'ensemble',
    type: 'Both',
    badge: 'badge-green',
    dot: '#10b981',
    typeTag: 'tag-ensemble',
    info: {
      'Type': 'Ensemble – Bagging',
      'Base Learner': 'Decision Trees',
      'Variance Reduction': 'High',
      'Feature Sampling': '√n_features'
    },
    theory: 'Random Forest is an ensemble of decision trees trained on random <b>bootstrap samples</b> (Bagging). Each tree also uses a random subset of features at each split. Final prediction is by <b>majority vote</b> (classification) or <b>averaging</b> (regression).',
    formula: 'ŷ = mode(tree₁(x), tree₂(x), ..., treeₖ(x))  [Classification]',
    points: [
      'Reduces variance (overfitting) compared to single decision tree',
      'Bootstrap Aggregating (Bagging) + Feature Randomness',
      'Out-of-Bag (OOB) samples provide built-in validation',
      'Parallelizable — each tree trains independently',
      'Feature importance via mean decrease in impurity',
      'Robust to outliers and noise'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np
<span class="imp">from</span> collections <span class="imp">import</span> Counter

<span class="cm"># Reuses DecisionTreeManual from above</span>
<span class="kw">class</span> <span class="cls">RandomForestManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">n_trees</span>=<span class="num">10</span>, <span class="param">max_depth</span>=<span class="num">10</span>,
                 <span class="param">min_samples</span>=<span class="num">2</span>, <span class="param">max_features</span>=<span class="none">None</span>):
        <span class="self">self</span>.n_trees = n_trees
        <span class="self">self</span>.max_depth = max_depth
        <span class="self">self</span>.min_samples = min_samples
        <span class="self">self</span>.max_features = max_features
        <span class="self">self</span>.trees = []

    <span class="kw">def</span> <span class="fn">_bootstrap_sample</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        n_samples = X.shape[<span class="num">0</span>]
        indices = np.random.choice(n_samples, n_samples, replace=<span class="bool">True</span>)
        <span class="kw">return</span> X[indices], y[indices]

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        <span class="self">self</span>.trees = []
        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_trees):
            tree = DecisionTreeManual(
                max_depth=<span class="self">self</span>.max_depth,
                min_samples=<span class="self">self</span>.min_samples
            )
            X_sample, y_sample = <span class="self">self</span>._bootstrap_sample(X, y)
            tree.fit(X_sample, y_sample)
            <span class="self">self</span>.trees.append(tree)

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="cm"># Collect predictions from all trees</span>
        tree_preds = np.array([t.predict(X) <span class="kw">for</span> t <span class="kw">in</span> <span class="self">self</span>.trees])
        <span class="cm"># Majority vote for each sample</span>
        final_preds = []
        <span class="kw">for</span> i <span class="kw">in</span> <span class="builtin">range</span>(X.shape[<span class="num">0</span>]):
            votes = tree_preds[:, i]
            final_preds.append(Counter(votes).most_common(<span class="num">1</span>)[<span class="num">0</span>][<span class="num">0</span>])
        <span class="kw">return</span> np.array(final_preds)`,
    libraryCode: `<span class="imp">from</span> sklearn.ensemble <span class="imp">import</span> RandomForestClassifier, RandomForestRegressor
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_iris
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split, cross_val_score
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> accuracy_score

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=<span class="num">0.2</span>, random_state=<span class="num">42</span>
)

clf = RandomForestClassifier(
    n_estimators=<span class="num">100</span>,      <span class="cm"># Number of trees</span>
    max_depth=<span class="num">10</span>,           <span class="cm"># Max depth per tree</span>
    min_samples_split=<span class="num">5</span>,    <span class="cm"># Min samples to split</span>
    max_features=<span class="str">'sqrt'</span>,    <span class="cm"># Features per split</span>
    oob_score=<span class="bool">True</span>,         <span class="cm"># Out-of-bag evaluation</span>
    random_state=<span class="num">42</span>,
    n_jobs=-<span class="num">1</span>              <span class="cm"># Use all CPU cores</span>
)
clf.fit(X_train, y_train)

<span class="builtin">print</span>(<span class="str">f"Accuracy: {accuracy_score(y_test, clf.predict(X_test)):.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"OOB Score: {clf.oob_score_:.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"Feature Importance: {clf.feature_importances_}"</span>)

<span class="cm"># Cross-validation</span>
scores = cross_val_score(clf, data.data, data.target, cv=<span class="num">5</span>)
<span class="builtin">print</span>(<span class="str">f"CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}"</span>)`
  },
  {
    id: 'svm',
    name: 'Support Vector Machine (SVM)',
    category: 'supervised',
    type: 'Classification',
    badge: 'badge-cyan',
    dot: '#06b6d4',
    typeTag: 'tag-supervised',
    info: {
      'Type': 'Supervised – Classification',
      'Decision Boundary': 'Hyperplane',
      'Kernels': 'Linear, RBF, Poly',
      'Key Concept': 'Maximum Margin'
    },
    theory: 'SVM finds the hyperplane that maximizes the <b>margin</b> between classes. Support vectors are the closest points to this boundary. The <b>kernel trick</b> maps data to higher dimensions for non-linear separation without explicitly computing the transformation.',
    formula: 'Minimize: ½||w||² + C Σ ξᵢ  subject to: yᵢ(w·xᵢ + b) ≥ 1 - ξᵢ',
    points: [
      'Maximize the margin between classes for better generalization',
      'C parameter: trade-off between margin width and misclassification',
      'Kernel trick: Linear, Polynomial, RBF (Gaussian), Sigmoid',
      'Effective in high-dimensional spaces',
      'Memory-efficient: only support vectors matter',
      'Not ideal for very large datasets (O(n²) to O(n³))'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">SVMManual</span>:
    <span class="cm">"""Linear SVM using Hinge Loss + SGD"""</span>
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">lr</span>=<span class="num">0.001</span>, <span class="param">lambda_param</span>=<span class="num">0.01</span>, <span class="param">n_iters</span>=<span class="num">1000</span>):
        <span class="self">self</span>.lr = lr
        <span class="self">self</span>.lambda_param = lambda_param
        <span class="self">self</span>.n_iters = n_iters

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        n_samples, n_features = X.shape
        <span class="cm"># Labels must be -1 or +1</span>
        y_ = np.where(y <= <span class="num">0</span>, -<span class="num">1</span>, <span class="num">1</span>)
        <span class="self">self</span>.w = np.zeros(n_features)
        <span class="self">self</span>.b = <span class="num">0</span>

        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_iters):
            <span class="kw">for</span> idx, xi <span class="kw">in</span> <span class="builtin">enumerate</span>(X):
                <span class="cm"># Check if correctly classified with margin</span>
                condition = y_[idx] * (xi @ <span class="self">self</span>.w - <span class="self">self</span>.b) >= <span class="num">1</span>
                <span class="kw">if</span> condition:
                    <span class="cm"># Only regularization gradient</span>
                    <span class="self">self</span>.w -= <span class="self">self</span>.lr * (<span class="num">2</span> * <span class="self">self</span>.lambda_param * <span class="self">self</span>.w)
                <span class="kw">else</span>:
                    <span class="cm"># Hinge loss gradient</span>
                    <span class="self">self</span>.w -= <span class="self">self</span>.lr * (
                        <span class="num">2</span> * <span class="self">self</span>.lambda_param * <span class="self">self</span>.w - y_[idx] * xi
                    )
                    <span class="self">self</span>.b -= <span class="self">self</span>.lr * y_[idx]

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        linear_output = X @ <span class="self">self</span>.w - <span class="self">self</span>.b
        <span class="kw">return</span> np.sign(linear_output)`,
    libraryCode: `<span class="imp">from</span> sklearn.svm <span class="imp">import</span> SVC, SVR
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_breast_cancer
<span class="imp">from</span> sklearn.preprocessing <span class="imp">import</span> StandardScaler
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> accuracy_score, classification_report

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=<span class="num">0.2</span>, random_state=<span class="num">42</span>
)

<span class="cm"># SVM requires feature scaling!</span>
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

<span class="cm"># RBF Kernel SVM</span>
svm = SVC(kernel=<span class="str">'rbf'</span>, C=<span class="num">1.0</span>, gamma=<span class="str">'scale'</span>)
svm.fit(X_train_s, y_train)

<span class="builtin">print</span>(<span class="str">f"Accuracy: {accuracy_score(y_test, svm.predict(X_test_s)):.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"Support Vectors: {svm.n_support_}"</span>)

<span class="cm"># Try different kernels</span>
<span class="kw">for</span> kernel <span class="kw">in</span> [<span class="str">'linear'</span>, <span class="str">'poly'</span>, <span class="str">'rbf'</span>, <span class="str">'sigmoid'</span>]:
    svm_k = SVC(kernel=kernel).fit(X_train_s, y_train)
    acc = accuracy_score(y_test, svm_k.predict(X_test_s))
    <span class="builtin">print</span>(<span class="str">f"{kernel:>8s} kernel → Accuracy: {acc:.4f}"</span>)`
  },
  {
    id: 'knn',
    name: 'K-Nearest Neighbors (KNN)',
    category: 'supervised',
    type: 'Both',
    badge: 'badge-orange',
    dot: '#f59e0b',
    typeTag: 'tag-supervised',
    info: {
      'Type': 'Instance-Based (Lazy)',
      'Distance Metric': 'Euclidean, Manhattan',
      'Key Param': 'K (num neighbors)',
      'No Training Phase': 'Yes'
    },
    theory: 'KNN is a <b>lazy learner</b> — it stores all training data and makes predictions at inference time by finding the K closest points using a distance metric. Classification: majority vote. Regression: mean of K neighbors.',
    formula: 'Euclidean: d(p,q) = √Σ(pᵢ − qᵢ)²  |  Manhattan: d = Σ|pᵢ − qᵢ|',
    points: [
      'No explicit training — all computation at prediction time',
      'Small K: low bias, high variance (overfitting)',
      'Large K: high bias, low variance (underfitting)',
      'Odd K recommended for binary classification to avoid ties',
      'Feature scaling is crucial (distances are scale-sensitive)',
      'Curse of dimensionality: performance degrades in high dimensions'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np
<span class="imp">from</span> collections <span class="imp">import</span> Counter

<span class="kw">class</span> <span class="cls">KNNManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">k</span>=<span class="num">5</span>):
        <span class="self">self</span>.k = k

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        <span class="self">self</span>.X_train = X
        <span class="self">self</span>.y_train = y

    <span class="kw">def</span> <span class="fn">_euclidean_distance</span>(<span class="self">self</span>, <span class="param">x1</span>, <span class="param">x2</span>):
        <span class="kw">return</span> np.sqrt(np.sum((x1 - x2) ** <span class="num">2</span>))

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        predictions = []
        <span class="kw">for</span> x <span class="kw">in</span> X:
            <span class="cm"># Compute distances to all training points</span>
            distances = [<span class="self">self</span>._euclidean_distance(x, x_train)
                         <span class="kw">for</span> x_train <span class="kw">in</span> <span class="self">self</span>.X_train]
            <span class="cm"># Get K nearest indices</span>
            k_indices = np.argsort(distances)[:<span class="self">self</span>.k]
            <span class="cm"># Get labels of K nearest</span>
            k_labels = <span class="self">self</span>.y_train[k_indices]
            <span class="cm"># Majority vote</span>
            most_common = Counter(k_labels).most_common(<span class="num">1</span>)
            predictions.append(most_common[<span class="num">0</span>][<span class="num">0</span>])
        <span class="kw">return</span> np.array(predictions)`,
    libraryCode: `<span class="imp">from</span> sklearn.neighbors <span class="imp">import</span> KNeighborsClassifier, KNeighborsRegressor
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_iris
<span class="imp">from</span> sklearn.preprocessing <span class="imp">import</span> StandardScaler
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> accuracy_score

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=<span class="num">0.2</span>, random_state=<span class="num">42</span>
)

<span class="cm"># Always scale for KNN!</span>
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

<span class="cm"># Find best K</span>
<span class="kw">for</span> k <span class="kw">in</span> [<span class="num">3</span>, <span class="num">5</span>, <span class="num">7</span>, <span class="num">9</span>, <span class="num">11</span>]:
    knn = KNeighborsClassifier(n_neighbors=k, metric=<span class="str">'euclidean'</span>)
    knn.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test_s))
    <span class="builtin">print</span>(<span class="str">f"K={k}: Accuracy = {acc:.4f}"</span>)`
  },
  {
    id: 'naive-bayes',
    name: 'Naive Bayes',
    category: 'supervised',
    type: 'Classification',
    badge: 'badge-teal',
    dot: '#14b8a6',
    typeTag: 'tag-supervised',
    info: {
      'Type': 'Probabilistic Classifier',
      'Assumption': 'Feature Independence',
      'Great For': 'Text Classification / NLP',
      'Variants': 'Gaussian, Multinomial, Bernoulli'
    },
    theory: 'Naive Bayes applies <b>Bayes\' Theorem</b> with a "naive" assumption that features are conditionally independent given the class. Despite this simplification, it works remarkably well for text classification, spam filtering, and more.',
    formula: 'P(y|X) = P(X|y) · P(y) / P(X)  →  P(y|x₁,...,xₙ) ∝ P(y) ∏ P(xᵢ|y)',
    points: [
      'Extremely fast training and prediction',
      'Works well with high-dimensional data (NLP, text)',
      'Gaussian NB: assumes features follow normal distribution',
      'Multinomial NB: good for word counts (TF-IDF, Bag of Words)',
      'Bernoulli NB: good for binary/boolean features',
      'Despite naive assumption, often competitive with complex models'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">GaussianNBManual</span>:
    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        <span class="self">self</span>.classes = np.unique(y)
        <span class="self">self</span>.params = {}  <span class="cm"># {class: (mean, var, prior)}</span>

        <span class="kw">for</span> c <span class="kw">in</span> <span class="self">self</span>.classes:
            X_c = X[y == c]
            <span class="self">self</span>.params[c] = {
                <span class="str">'mean'</span>: X_c.mean(axis=<span class="num">0</span>),
                <span class="str">'var'</span>: X_c.var(axis=<span class="num">0</span>) + <span class="num">1e-9</span>,  <span class="cm"># Smoothing</span>
                <span class="str">'prior'</span>: <span class="builtin">len</span>(X_c) / <span class="builtin">len</span>(X)
            }

    <span class="kw">def</span> <span class="fn">_gaussian_pdf</span>(<span class="self">self</span>, <span class="param">x</span>, <span class="param">mean</span>, <span class="param">var</span>):
        <span class="cm"># P(xᵢ | y) using Gaussian distribution</span>
        coeff = <span class="num">1</span> / np.sqrt(<span class="num">2</span> * np.pi * var)
        exponent = np.exp(-((x - mean) ** <span class="num">2</span>) / (<span class="num">2</span> * var))
        <span class="kw">return</span> coeff * exponent

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        predictions = []
        <span class="kw">for</span> x <span class="kw">in</span> X:
            posteriors = []
            <span class="kw">for</span> c <span class="kw">in</span> <span class="self">self</span>.classes:
                p = <span class="self">self</span>.params[c]
                <span class="cm"># Log posterior to avoid underflow</span>
                log_prior = np.log(p[<span class="str">'prior'</span>])
                log_likelihood = np.sum(np.log(
                    <span class="self">self</span>._gaussian_pdf(x, p[<span class="str">'mean'</span>], p[<span class="str">'var'</span>])
                ))
                posteriors.append(log_prior + log_likelihood)
            predictions.append(<span class="self">self</span>.classes[np.argmax(posteriors)])
        <span class="kw">return</span> np.array(predictions)`,
    libraryCode: `<span class="imp">from</span> sklearn.naive_bayes <span class="imp">import</span> GaussianNB, MultinomialNB, BernoulliNB
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_iris
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> accuracy_score, classification_report

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=<span class="num">0.2</span>, random_state=<span class="num">42</span>
)

<span class="cm"># Gaussian Naive Bayes (continuous features)</span>
gnb = GaussianNB()
gnb.fit(X_train, y_train)
<span class="builtin">print</span>(<span class="str">f"GaussianNB Accuracy: {accuracy_score(y_test, gnb.predict(X_test)):.4f}"</span>)

<span class="cm"># For text classification (word counts):</span>
<span class="cm"># mnb = MultinomialNB(alpha=1.0)  # alpha = Laplace smoothing</span>
<span class="cm"># mnb.fit(X_tfidf_train, y_train)</span>

<span class="cm"># For binary features:</span>
<span class="cm"># bnb = BernoulliNB()</span>
<span class="cm"># bnb.fit(X_binary_train, y_train)</span>`
  },
  {
    id: 'gradient-boosting',
    name: 'Gradient Boosting (GBM)',
    category: 'ensemble',
    type: 'Both',
    badge: 'badge-green',
    dot: '#10b981',
    typeTag: 'tag-ensemble',
    info: {
      'Type': 'Ensemble – Boosting',
      'Base Learner': 'Decision Trees (shallow)',
      'Approach': 'Sequential, Error-Correcting',
      'Libraries': 'XGBoost, LightGBM, CatBoost'
    },
    theory: 'Gradient Boosting builds trees <b>sequentially</b>, where each new tree corrects the errors (residuals) of the previous ensemble. It performs <b>gradient descent in function space</b>, minimizing a loss function by adding weak learners.',
    formula: 'Fₘ(x) = Fₘ₋₁(x) + η · hₘ(x)  where hₘ fits the negative gradient (residuals)',
    points: [
      'Each tree fits the negative gradient (pseudo-residuals) of the loss',
      'Learning rate (η) controls contribution of each tree',
      'Lower learning rate + more trees = better generalization',
      'XGBoost: adds regularization + parallel computation',
      'LightGBM: histogram-based, leaf-wise growth (faster)',
      'CatBoost: handles categorical features natively',
      'Usually outperforms Random Forest on structured/tabular data'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np
<span class="imp">from</span> sklearn.tree <span class="imp">import</span> DecisionTreeRegressor

<span class="kw">class</span> <span class="cls">GradientBoostingManual</span>:
    <span class="cm">"""Simplified GBM for Regression"""</span>
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">n_estimators</span>=<span class="num">100</span>, <span class="param">lr</span>=<span class="num">0.1</span>, <span class="param">max_depth</span>=<span class="num">3</span>):
        <span class="self">self</span>.n_estimators = n_estimators
        <span class="self">self</span>.lr = lr
        <span class="self">self</span>.max_depth = max_depth
        <span class="self">self</span>.trees = []

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        <span class="cm"># Initialize with mean</span>
        <span class="self">self</span>.base_pred = np.mean(y)
        current_pred = np.full_like(y, <span class="self">self</span>.base_pred, dtype=np.float64)

        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_estimators):
            <span class="cm"># Compute pseudo-residuals (negative gradient of MSE)</span>
            residuals = y - current_pred

            <span class="cm"># Fit a weak learner to residuals</span>
            tree = DecisionTreeRegressor(max_depth=<span class="self">self</span>.max_depth)
            tree.fit(X, residuals)
            <span class="self">self</span>.trees.append(tree)

            <span class="cm"># Update predictions</span>
            current_pred += <span class="self">self</span>.lr * tree.predict(X)

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        pred = np.full(X.shape[<span class="num">0</span>], <span class="self">self</span>.base_pred)
        <span class="kw">for</span> tree <span class="kw">in</span> <span class="self">self</span>.trees:
            pred += <span class="self">self</span>.lr * tree.predict(X)
        <span class="kw">return</span> pred`,
    libraryCode: `<span class="imp">from</span> sklearn.ensemble <span class="imp">import</span> GradientBoostingClassifier
<span class="imp">import</span> xgboost <span class="imp">as</span> xgb
<span class="imp">import</span> lightgbm <span class="imp">as</span> lgb
<span class="imp">from</span> catboost <span class="imp">import</span> CatBoostClassifier
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_breast_cancer
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> accuracy_score

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=<span class="num">0.2</span>, random_state=<span class="num">42</span>
)

<span class="cm"># ── Sklearn GBM ──</span>
gbm = GradientBoostingClassifier(
    n_estimators=<span class="num">200</span>, learning_rate=<span class="num">0.1</span>, max_depth=<span class="num">3</span>
)
gbm.fit(X_train, y_train)
<span class="builtin">print</span>(<span class="str">f"Sklearn GBM: {accuracy_score(y_test, gbm.predict(X_test)):.4f}"</span>)

<span class="cm"># ── XGBoost ──</span>
xgb_clf = xgb.XGBClassifier(
    n_estimators=<span class="num">200</span>, learning_rate=<span class="num">0.1</span>, max_depth=<span class="num">3</span>,
    use_label_encoder=<span class="bool">False</span>, eval_metric=<span class="str">'logloss'</span>
)
xgb_clf.fit(X_train, y_train)
<span class="builtin">print</span>(<span class="str">f"XGBoost:     {accuracy_score(y_test, xgb_clf.predict(X_test)):.4f}"</span>)

<span class="cm"># ── LightGBM ──</span>
lgb_clf = lgb.LGBMClassifier(n_estimators=<span class="num">200</span>, learning_rate=<span class="num">0.1</span>, verbose=-<span class="num">1</span>)
lgb_clf.fit(X_train, y_train)
<span class="builtin">print</span>(<span class="str">f"LightGBM:    {accuracy_score(y_test, lgb_clf.predict(X_test)):.4f}"</span>)

<span class="cm"># ── CatBoost ──</span>
cat_clf = CatBoostClassifier(iterations=<span class="num">200</span>, learning_rate=<span class="num">0.1</span>, verbose=<span class="num">0</span>)
cat_clf.fit(X_train, y_train)
<span class="builtin">print</span>(<span class="str">f"CatBoost:    {accuracy_score(y_test, cat_clf.predict(X_test)):.4f}"</span>)`
  },
  {
    id: 'adaboost',
    name: 'AdaBoost',
    category: 'ensemble',
    type: 'Classification',
    badge: 'badge-green',
    dot: '#10b981',
    typeTag: 'tag-ensemble',
    info: {
      'Type': 'Ensemble – Boosting',
      'Base Learner': 'Decision Stumps',
      'Focus': 'Reweights misclassified samples',
      'Sensitivity': 'Noisy data & outliers'
    },
    theory: 'AdaBoost (Adaptive Boosting) sequentially trains weak classifiers, giving <b>higher weights to misclassified samples</b> so subsequent learners focus on hard examples. Final prediction is a weighted majority vote.',
    formula: 'αₜ = ½ ln((1 − εₜ) / εₜ)  |  H(x) = sign(Σ αₜ · hₜ(x))',
    points: [
      'Assigns higher weights to misclassified samples each round',
      'Each classifier gets a weight (α) based on its accuracy',
      'Default base learner: Decision Stump (depth=1 tree)',
      'Less prone to overfitting compared to single complex models',
      'Sensitive to noisy data and outliers (upweights errors)',
      'Exponential loss function'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">DecisionStump</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>):
        <span class="self">self</span>.feature = <span class="none">None</span>
        <span class="self">self</span>.threshold = <span class="none">None</span>
        <span class="self">self</span>.polarity = <span class="num">1</span>
        <span class="self">self</span>.alpha = <span class="none">None</span>

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        n = X.shape[<span class="num">0</span>]
        pred = np.ones(n)
        <span class="kw">if</span> <span class="self">self</span>.polarity == <span class="num">1</span>:
            pred[X[:, <span class="self">self</span>.feature] < <span class="self">self</span>.threshold] = -<span class="num">1</span>
        <span class="kw">else</span>:
            pred[X[:, <span class="self">self</span>.feature] >= <span class="self">self</span>.threshold] = -<span class="num">1</span>
        <span class="kw">return</span> pred

<span class="kw">class</span> <span class="cls">AdaBoostManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">n_estimators</span>=<span class="num">50</span>):
        <span class="self">self</span>.n_estimators = n_estimators
        <span class="self">self</span>.stumps = []

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        n_samples = X.shape[<span class="num">0</span>]
        w = np.full(n_samples, <span class="num">1</span> / n_samples)

        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_estimators):
            stump = DecisionStump()
            min_error = <span class="builtin">float</span>(<span class="str">'inf'</span>)

            <span class="cm"># Find best stump</span>
            <span class="kw">for</span> feat <span class="kw">in</span> <span class="builtin">range</span>(X.shape[<span class="num">1</span>]):
                <span class="kw">for</span> thresh <span class="kw">in</span> np.unique(X[:, feat]):
                    <span class="kw">for</span> pol <span class="kw">in</span> [<span class="num">1</span>, -<span class="num">1</span>]:
                        s = DecisionStump()
                        s.feature, s.threshold, s.polarity = feat, thresh, pol
                        pred = s.predict(X)
                        err = np.sum(w[pred != y])
                        <span class="kw">if</span> err < min_error:
                            min_error = err
                            stump = s

            <span class="cm"># Classifier weight</span>
            eps = <span class="builtin">max</span>(min_error, <span class="num">1e-10</span>)
            stump.alpha = <span class="num">0.5</span> * np.log((<span class="num">1</span> - eps) / eps)

            <span class="cm"># Update sample weights</span>
            preds = stump.predict(X)
            w *= np.exp(-stump.alpha * y * preds)
            w /= np.sum(w)

            <span class="self">self</span>.stumps.append(stump)

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="kw">return</span> np.sign(np.sum(
            [s.alpha * s.predict(X) <span class="kw">for</span> s <span class="kw">in</span> <span class="self">self</span>.stumps], axis=<span class="num">0</span>
        ))`,
    libraryCode: `<span class="imp">from</span> sklearn.ensemble <span class="imp">import</span> AdaBoostClassifier
<span class="imp">from</span> sklearn.tree <span class="imp">import</span> DecisionTreeClassifier
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_breast_cancer
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> accuracy_score

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=<span class="num">0.2</span>, random_state=<span class="num">42</span>
)

ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=<span class="num">1</span>),  <span class="cm"># Stumps</span>
    n_estimators=<span class="num">200</span>,
    learning_rate=<span class="num">0.5</span>,
    algorithm=<span class="str">'SAMME'</span>,
    random_state=<span class="num">42</span>
)
ada.fit(X_train, y_train)

<span class="builtin">print</span>(<span class="str">f"AdaBoost Accuracy: {accuracy_score(y_test, ada.predict(X_test)):.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"Feature Importances: {ada.feature_importances_[:5]}"</span>)`
  },

  // ─── UNSUPERVISED ───
  {
    id: 'kmeans',
    name: 'K-Means Clustering',
    category: 'unsupervised',
    type: 'Clustering',
    badge: 'badge-purple',
    dot: '#8b5cf6',
    typeTag: 'tag-unsupervised',
    info: {
      'Type': 'Unsupervised – Clustering',
      'Key Param': 'K (num clusters)',
      'Algorithm': 'Iterative (EM-style)',
      'Convergence': 'Local optimum'
    },
    theory: 'K-Means partitions data into K clusters by iteratively: (1) assigning each point to the nearest centroid, and (2) updating centroids to be the mean of assigned points. Minimizes <b>within-cluster sum of squares (WCSS / inertia)</b>.',
    formula: 'J = Σⱼ Σᵢ∈Cⱼ ||xᵢ − μⱼ||²  (minimize inertia)',
    points: [
      'Initialize centroids randomly (K-Means++ is better)',
      'Converges to local minimum — run multiple times',
      'Use Elbow Method or Silhouette Score to find optimal K',
      'Assumes spherical, equally-sized clusters',
      'Sensitive to outliers and initialization',
      'Time complexity: O(n × K × d × iterations)'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">KMeansManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">k</span>=<span class="num">3</span>, <span class="param">max_iters</span>=<span class="num">100</span>):
        <span class="self">self</span>.k = k
        <span class="self">self</span>.max_iters = max_iters

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>):
        n_samples = X.shape[<span class="num">0</span>]
        <span class="cm"># Random initialization</span>
        random_indices = np.random.choice(n_samples, <span class="self">self</span>.k, replace=<span class="bool">False</span>)
        <span class="self">self</span>.centroids = X[random_indices]

        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.max_iters):
            <span class="cm"># Assign clusters</span>
            <span class="self">self</span>.labels = <span class="self">self</span>._assign_clusters(X)

            <span class="cm"># Update centroids</span>
            new_centroids = np.array([
                X[<span class="self">self</span>.labels == i].mean(axis=<span class="num">0</span>)
                <span class="kw">for</span> i <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.k)
            ])

            <span class="cm"># Check convergence</span>
            <span class="kw">if</span> np.allclose(<span class="self">self</span>.centroids, new_centroids):
                <span class="kw">break</span>
            <span class="self">self</span>.centroids = new_centroids

    <span class="kw">def</span> <span class="fn">_assign_clusters</span>(<span class="self">self</span>, <span class="param">X</span>):
        distances = np.array([
            np.linalg.norm(X - c, axis=<span class="num">1</span>)
            <span class="kw">for</span> c <span class="kw">in</span> <span class="self">self</span>.centroids
        ]).T
        <span class="kw">return</span> np.argmin(distances, axis=<span class="num">1</span>)

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="kw">return</span> <span class="self">self</span>._assign_clusters(X)`,
    libraryCode: `<span class="imp">from</span> sklearn.cluster <span class="imp">import</span> KMeans
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> make_blobs
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> silhouette_score
<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="cm"># Generate clustered data</span>
X, y_true = make_blobs(n_samples=<span class="num">300</span>, centers=<span class="num">4</span>, random_state=<span class="num">42</span>)

<span class="cm"># Elbow Method: find optimal K</span>
inertias = []
<span class="kw">for</span> k <span class="kw">in</span> <span class="builtin">range</span>(<span class="num">2</span>, <span class="num">10</span>):
    km = KMeans(n_clusters=k, random_state=<span class="num">42</span>, n_init=<span class="num">10</span>)
    km.fit(X)
    inertias.append(km.inertia_)
    <span class="builtin">print</span>(<span class="str">f"K={k}: Inertia={km.inertia_:.1f}, Silhouette={silhouette_score(X, km.labels_):.3f}"</span>)

<span class="cm"># Final model with optimal K</span>
km = KMeans(n_clusters=<span class="num">4</span>, init=<span class="str">'k-means++'</span>, n_init=<span class="num">10</span>, random_state=<span class="num">42</span>)
km.fit(X)
<span class="builtin">print</span>(<span class="str">f"Cluster Centers:\\n{km.cluster_centers_}"</span>)
<span class="builtin">print</span>(<span class="str">f"Labels: {km.labels_[:10]}"</span>)`
  },
  {
    id: 'dbscan',
    name: 'DBSCAN',
    category: 'unsupervised',
    type: 'Clustering',
    badge: 'badge-purple',
    dot: '#8b5cf6',
    typeTag: 'tag-unsupervised',
    info: {
      'Type': 'Density-Based Clustering',
      'Key Params': 'eps, min_samples',
      'Finds Outliers': 'Yes (noise label = -1)',
      'Cluster Shape': 'Arbitrary'
    },
    theory: 'DBSCAN (Density-Based Spatial Clustering) groups points that are closely packed together. Points in low-density regions are marked as <b>outliers (noise)</b>. Unlike K-Means, it can find <b>arbitrarily shaped clusters</b> and does NOT require specifying K.',
    formula: 'Core point: |N_eps(p)| ≥ min_samples  |  eps = neighborhood radius',
    points: [
      'No need to specify number of clusters — discovers them',
      'Core points: ≥ min_samples within eps radius',
      'Border points: within eps of a core point but not core themselves',
      'Noise points: neither core nor border (outliers)',
      'Cannot handle clusters of varying densities',
      'Use k-distance plot to choose eps parameter'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">DBSCANManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">eps</span>=<span class="num">0.5</span>, <span class="param">min_samples</span>=<span class="num">5</span>):
        <span class="self">self</span>.eps = eps
        <span class="self">self</span>.min_samples = min_samples

    <span class="kw">def</span> <span class="fn">_get_neighbors</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">idx</span>):
        distances = np.linalg.norm(X - X[idx], axis=<span class="num">1</span>)
        <span class="kw">return</span> np.where(distances <= <span class="self">self</span>.eps)[<span class="num">0</span>]

    <span class="kw">def</span> <span class="fn">fit_predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        labels = np.full(X.shape[<span class="num">0</span>], -<span class="num">1</span>)  <span class="cm"># -1 = noise</span>
        cluster_id = <span class="num">0</span>

        <span class="kw">for</span> i <span class="kw">in</span> <span class="builtin">range</span>(X.shape[<span class="num">0</span>]):
            <span class="kw">if</span> labels[i] != -<span class="num">1</span>:
                <span class="kw">continue</span>
            neighbors = <span class="self">self</span>._get_neighbors(X, i)
            <span class="kw">if</span> <span class="builtin">len</span>(neighbors) < <span class="self">self</span>.min_samples:
                <span class="kw">continue</span>  <span class="cm"># Noise point</span>

            <span class="cm"># Expand cluster</span>
            labels[i] = cluster_id
            queue = <span class="builtin">list</span>(neighbors)
            <span class="kw">while</span> queue:
                q = queue.pop(<span class="num">0</span>)
                <span class="kw">if</span> labels[q] == -<span class="num">1</span>:
                    labels[q] = cluster_id
                <span class="kw">if</span> labels[q] != -<span class="num">1</span> <span class="kw">and</span> labels[q] != cluster_id:
                    <span class="kw">continue</span>
                labels[q] = cluster_id
                q_neighbors = <span class="self">self</span>._get_neighbors(X, q)
                <span class="kw">if</span> <span class="builtin">len</span>(q_neighbors) >= <span class="self">self</span>.min_samples:
                    queue.extend(q_neighbors)
            cluster_id += <span class="num">1</span>

        <span class="kw">return</span> labels`,
    libraryCode: `<span class="imp">from</span> sklearn.cluster <span class="imp">import</span> DBSCAN
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> make_moons
<span class="imp">from</span> sklearn.preprocessing <span class="imp">import</span> StandardScaler
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> silhouette_score

<span class="cm"># Non-linearly separable data</span>
X, _ = make_moons(n_samples=<span class="num">300</span>, noise=<span class="num">0.1</span>, random_state=<span class="num">42</span>)
X = StandardScaler().fit_transform(X)

db = DBSCAN(eps=<span class="num">0.3</span>, min_samples=<span class="num">5</span>)
labels = db.fit_predict(X)

n_clusters = <span class="builtin">len</span>(<span class="builtin">set</span>(labels) - {-<span class="num">1</span>})
n_noise = <span class="builtin">list</span>(labels).count(-<span class="num">1</span>)
<span class="builtin">print</span>(<span class="str">f"Clusters found: {n_clusters}"</span>)
<span class="builtin">print</span>(<span class="str">f"Noise points: {n_noise}"</span>)
<span class="kw">if</span> n_clusters > <span class="num">1</span>:
    mask = labels != -<span class="num">1</span>
    <span class="builtin">print</span>(<span class="str">f"Silhouette: {silhouette_score(X[mask], labels[mask]):.3f}"</span>)`
  },
  {
    id: 'hierarchical',
    name: 'Hierarchical Clustering',
    category: 'unsupervised',
    type: 'Clustering',
    badge: 'badge-purple',
    dot: '#8b5cf6',
    typeTag: 'tag-unsupervised',
    info: {
      'Type': 'Agglomerative / Divisive',
      'Visualization': 'Dendrogram',
      'Linkage': 'Single, Complete, Average, Ward',
      'No K needed': 'Cut dendrogram at threshold'
    },
    theory: 'Hierarchical Clustering builds a tree (dendrogram) of clusters. <b>Agglomerative</b> (bottom-up): starts with individual points, merges closest pairs. <b>Divisive</b> (top-down): starts with one cluster, recursively splits. Cut the dendrogram at a desired level to get K clusters.',
    formula: 'Ward linkage: Minimize Δ(inertia) at each merge step',
    points: [
      'No need to pre-specify K — choose by cutting dendrogram',
      'Single linkage: min distance (chaining problem)',
      'Complete linkage: max distance (compact clusters)',
      'Ward linkage: minimizes variance increase (most common)',
      'Dendrogram provides intuitive visualization of cluster hierarchy',
      'O(n³) time, O(n²) space — not ideal for large datasets'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">AgglomerativeManual</span>:
    <span class="cm">"""Simple Agglomerative with Single Linkage"""</span>
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">n_clusters</span>=<span class="num">3</span>):
        <span class="self">self</span>.n_clusters = n_clusters

    <span class="kw">def</span> <span class="fn">fit_predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        n = X.shape[<span class="num">0</span>]
        <span class="cm"># Each point starts as its own cluster</span>
        clusters = {i: [i] <span class="kw">for</span> i <span class="kw">in</span> <span class="builtin">range</span>(n)}

        <span class="cm"># Compute pairwise distances</span>
        dist_matrix = np.full((n, n), np.inf)
        <span class="kw">for</span> i <span class="kw">in</span> <span class="builtin">range</span>(n):
            <span class="kw">for</span> j <span class="kw">in</span> <span class="builtin">range</span>(i+<span class="num">1</span>, n):
                d = np.linalg.norm(X[i] - X[j])
                dist_matrix[i][j] = d
                dist_matrix[j][i] = d

        <span class="kw">while</span> <span class="builtin">len</span>(clusters) > <span class="self">self</span>.n_clusters:
            <span class="cm"># Find closest pair of clusters (single linkage)</span>
            min_dist = np.inf
            merge_i, merge_j = -<span class="num">1</span>, -<span class="num">1</span>
            keys = <span class="builtin">list</span>(clusters.keys())
            <span class="kw">for</span> a <span class="kw">in</span> <span class="builtin">range</span>(<span class="builtin">len</span>(keys)):
                <span class="kw">for</span> b <span class="kw">in</span> <span class="builtin">range</span>(a+<span class="num">1</span>, <span class="builtin">len</span>(keys)):
                    <span class="kw">for</span> pi <span class="kw">in</span> clusters[keys[a]]:
                        <span class="kw">for</span> pj <span class="kw">in</span> clusters[keys[b]]:
                            <span class="kw">if</span> dist_matrix[pi][pj] < min_dist:
                                min_dist = dist_matrix[pi][pj]
                                merge_i, merge_j = keys[a], keys[b]

            <span class="cm"># Merge clusters</span>
            clusters[merge_i].extend(clusters[merge_j])
            <span class="kw">del</span> clusters[merge_j]

        <span class="cm"># Assign labels</span>
        labels = np.zeros(n, dtype=<span class="builtin">int</span>)
        <span class="kw">for</span> label, (_, indices) <span class="kw">in</span> <span class="builtin">enumerate</span>(clusters.items()):
            <span class="kw">for</span> idx <span class="kw">in</span> indices:
                labels[idx] = label
        <span class="kw">return</span> labels`,
    libraryCode: `<span class="imp">from</span> sklearn.cluster <span class="imp">import</span> AgglomerativeClustering
<span class="imp">from</span> scipy.cluster.hierarchy <span class="imp">import</span> dendrogram, linkage
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> make_blobs
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> silhouette_score

X, _ = make_blobs(n_samples=<span class="num">150</span>, centers=<span class="num">3</span>, random_state=<span class="num">42</span>)

<span class="cm"># Agglomerative Clustering</span>
hc = AgglomerativeClustering(
    n_clusters=<span class="num">3</span>,
    linkage=<span class="str">'ward'</span>  <span class="cm"># 'single', 'complete', 'average', 'ward'</span>
)
labels = hc.fit_predict(X)
<span class="builtin">print</span>(<span class="str">f"Silhouette Score: {silhouette_score(X, labels):.3f}"</span>)

<span class="cm"># For dendrogram visualization:</span>
<span class="cm"># Z = linkage(X, method='ward')</span>
<span class="cm"># dendrogram(Z)</span>`
  },
  {
    id: 'pca',
    name: 'PCA (Principal Component Analysis)',
    category: 'unsupervised',
    type: 'Dimensionality Reduction',
    badge: 'badge-pink',
    dot: '#ec4899',
    typeTag: 'tag-unsupervised',
    info: {
      'Type': 'Dimensionality Reduction',
      'Method': 'Eigenvalue Decomposition',
      'Preserves': 'Maximum Variance',
      'Assumption': 'Linear relationships'
    },
    theory: 'PCA finds the directions (principal components) of <b>maximum variance</b> in the data and projects it onto a lower-dimensional subspace. It does this via <b>eigenvalue decomposition</b> of the covariance matrix or <b>SVD</b>.',
    formula: 'Covariance: C = (1/n) XᵀX  →  Eigendecomposition: C = VΛVᵀ',
    points: [
      'Step 1: Standardize features (zero mean, unit variance)',
      'Step 2: Compute covariance matrix',
      'Step 3: Eigendecomposition → eigenvalues + eigenvectors',
      'Step 4: Select top k eigenvectors (components)',
      'Step 5: Project data onto k-dimensional subspace',
      'Explained variance ratio tells how much info each component captures'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">PCAManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">n_components</span>=<span class="num">2</span>):
        <span class="self">self</span>.n_components = n_components

    <span class="kw">def</span> <span class="fn">fit_transform</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="cm"># Step 1: Center the data</span>
        <span class="self">self</span>.mean = np.mean(X, axis=<span class="num">0</span>)
        X_centered = X - <span class="self">self</span>.mean

        <span class="cm"># Step 2: Covariance matrix</span>
        cov_matrix = np.cov(X_centered, rowvar=<span class="bool">False</span>)

        <span class="cm"># Step 3: Eigenvalue decomposition</span>
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        <span class="cm"># Step 4: Sort by eigenvalue (descending)</span>
        sorted_idx = np.argsort(eigenvalues)[::-<span class="num">1</span>]
        eigenvalues = eigenvalues[sorted_idx]
        eigenvectors = eigenvectors[:, sorted_idx]

        <span class="cm"># Step 5: Select top k components</span>
        <span class="self">self</span>.components = eigenvectors[:, :<span class="self">self</span>.n_components]
        <span class="self">self</span>.explained_variance = eigenvalues[:<span class="self">self</span>.n_components]
        <span class="self">self</span>.explained_variance_ratio = (
            <span class="self">self</span>.explained_variance / np.sum(eigenvalues)
        )

        <span class="cm"># Project data</span>
        <span class="kw">return</span> X_centered @ <span class="self">self</span>.components

    <span class="kw">def</span> <span class="fn">transform</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="kw">return</span> (X - <span class="self">self</span>.mean) @ <span class="self">self</span>.components`,
    libraryCode: `<span class="imp">from</span> sklearn.decomposition <span class="imp">import</span> PCA
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_iris
<span class="imp">from</span> sklearn.preprocessing <span class="imp">import</span> StandardScaler

data = load_iris()
X = StandardScaler().fit_transform(data.data)

<span class="cm"># Full PCA to see variance explained</span>
pca_full = PCA()
pca_full.fit(X)
<span class="builtin">print</span>(<span class="str">"Explained Variance Ratio:"</span>, pca_full.explained_variance_ratio_)
<span class="builtin">print</span>(<span class="str">"Cumulative:"</span>, pca_full.explained_variance_ratio_.cumsum())

<span class="cm"># Reduce to 2D</span>
pca = PCA(n_components=<span class="num">2</span>)
X_2d = pca.fit_transform(X)
<span class="builtin">print</span>(<span class="str">f"Original shape: {X.shape} → Reduced: {X_2d.shape}"</span>)
<span class="builtin">print</span>(<span class="str">f"Variance retained: {sum(pca.explained_variance_ratio_)*100:.1f}%"</span>)`
  },

  // ─── NEURAL NETWORK ───
  {
    id: 'perceptron',
    name: 'Perceptron / Neural Network',
    category: 'deep',
    type: 'Classification',
    badge: 'badge-pink',
    dot: '#ec4899',
    typeTag: 'tag-deep',
    info: {
      'Type': 'Neural Network',
      'Layers': 'Single / Multi-Layer',
      'Activation': 'Step / Sigmoid / ReLU',
      'Learns': 'Non-linear boundaries (MLP)'
    },
    theory: 'The <b>Perceptron</b> is the simplest neural network — a single neuron with a step activation. A <b>Multi-Layer Perceptron (MLP)</b> stacks multiple layers with non-linear activations, trained via <b>backpropagation</b>. MLPs are universal function approximators.',
    formula: 'Forward: z = Wx + b, a = σ(z)  |  Backprop: ∂L/∂W = ∂L/∂a · ∂a/∂z · ∂z/∂W',
    points: [
      'Perceptron: binary classifier with step function, only linear boundaries',
      'MLP: hidden layers + non-linear activations = non-linear boundaries',
      'Backpropagation: chain rule applied layer by layer (reverse mode AD)',
      'Activation functions: ReLU, Sigmoid, Tanh, Softmax (see Activations tab)',
      'Regularization: Dropout, L2, Early stopping, Batch Normalization',
      'Optimizers: SGD, Adam, RMSprop, AdaGrad'
    ],
    manualCode: `<span class="imp">import</span> numpy <span class="imp">as</span> np

<span class="kw">class</span> <span class="cls">Perceptron</span>:
    <span class="cm">"""Single Layer Perceptron"""</span>
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">lr</span>=<span class="num">0.01</span>, <span class="param">n_iters</span>=<span class="num">1000</span>):
        <span class="self">self</span>.lr = lr
        <span class="self">self</span>.n_iters = n_iters

    <span class="kw">def</span> <span class="fn">_step</span>(<span class="self">self</span>, <span class="param">x</span>):
        <span class="kw">return</span> np.where(x >= <span class="num">0</span>, <span class="num">1</span>, <span class="num">0</span>)

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>):
        n_samples, n_features = X.shape
        <span class="self">self</span>.weights = np.zeros(n_features)
        <span class="self">self</span>.bias = <span class="num">0</span>
        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(<span class="self">self</span>.n_iters):
            <span class="kw">for</span> idx, xi <span class="kw">in</span> <span class="builtin">enumerate</span>(X):
                y_pred = <span class="self">self</span>._step(xi @ <span class="self">self</span>.weights + <span class="self">self</span>.bias)
                update = <span class="self">self</span>.lr * (y[idx] - y_pred)
                <span class="self">self</span>.weights += update * xi
                <span class="self">self</span>.bias += update

    <span class="kw">def</span> <span class="fn">predict</span>(<span class="self">self</span>, <span class="param">X</span>):
        <span class="kw">return</span> <span class="self">self</span>._step(X @ <span class="self">self</span>.weights + <span class="self">self</span>.bias)

<span class="cm"># ── Multi-Layer Perceptron (2-layer) ──</span>
<span class="kw">class</span> <span class="cls">MLPManual</span>:
    <span class="kw">def</span> <span class="fn">__init__</span>(<span class="self">self</span>, <span class="param">input_dim</span>, <span class="param">hidden_dim</span>, <span class="param">output_dim</span>, <span class="param">lr</span>=<span class="num">0.01</span>):
        <span class="self">self</span>.W1 = np.random.randn(input_dim, hidden_dim) * <span class="num">0.01</span>
        <span class="self">self</span>.b1 = np.zeros(hidden_dim)
        <span class="self">self</span>.W2 = np.random.randn(hidden_dim, output_dim) * <span class="num">0.01</span>
        <span class="self">self</span>.b2 = np.zeros(output_dim)
        <span class="self">self</span>.lr = lr

    <span class="kw">def</span> <span class="fn">_sigmoid</span>(<span class="self">self</span>, <span class="param">z</span>):
        <span class="kw">return</span> <span class="num">1</span> / (<span class="num">1</span> + np.exp(-np.clip(z, -<span class="num">500</span>, <span class="num">500</span>)))

    <span class="kw">def</span> <span class="fn">fit</span>(<span class="self">self</span>, <span class="param">X</span>, <span class="param">y</span>, <span class="param">epochs</span>=<span class="num">100</span>):
        <span class="kw">for</span> _ <span class="kw">in</span> <span class="builtin">range</span>(epochs):
            <span class="cm"># Forward pass</span>
            z1 = X @ <span class="self">self</span>.W1 + <span class="self">self</span>.b1
            a1 = <span class="self">self</span>._sigmoid(z1)       <span class="cm"># Hidden layer</span>
            z2 = a1 @ <span class="self">self</span>.W2 + <span class="self">self</span>.b2
            a2 = <span class="self">self</span>._sigmoid(z2)       <span class="cm"># Output layer</span>

            <span class="cm"># Backpropagation</span>
            m = X.shape[<span class="num">0</span>]
            dz2 = a2 - y.reshape(-<span class="num">1</span>, <span class="num">1</span>)
            dW2 = (<span class="num">1</span>/m) * (a1.T @ dz2)
            db2 = (<span class="num">1</span>/m) * np.sum(dz2, axis=<span class="num">0</span>)
            dz1 = (dz2 @ <span class="self">self</span>.W2.T) * a1 * (<span class="num">1</span> - a1)
            dW1 = (<span class="num">1</span>/m) * (X.T @ dz1)
            db1 = (<span class="num">1</span>/m) * np.sum(dz1, axis=<span class="num">0</span>)

            <span class="cm"># Update weights</span>
            <span class="self">self</span>.W2 -= <span class="self">self</span>.lr * dW2
            <span class="self">self</span>.b2 -= <span class="self">self</span>.lr * db2
            <span class="self">self</span>.W1 -= <span class="self">self</span>.lr * dW1
            <span class="self">self</span>.b1 -= <span class="self">self</span>.lr * db1`,
    libraryCode: `<span class="imp">from</span> sklearn.neural_network <span class="imp">import</span> MLPClassifier
<span class="imp">from</span> sklearn.datasets <span class="imp">import</span> load_digits
<span class="imp">from</span> sklearn.model_selection <span class="imp">import</span> train_test_split
<span class="imp">from</span> sklearn.preprocessing <span class="imp">import</span> StandardScaler
<span class="imp">from</span> sklearn.metrics <span class="imp">import</span> accuracy_score

data = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=<span class="num">0.2</span>, random_state=<span class="num">42</span>
)
X_train = StandardScaler().fit_transform(X_train)
X_test = StandardScaler().fit_transform(X_test)

mlp = MLPClassifier(
    hidden_layer_sizes=(<span class="num">128</span>, <span class="num">64</span>),   <span class="cm"># Two hidden layers</span>
    activation=<span class="str">'relu'</span>,              <span class="cm"># 'relu', 'tanh', 'logistic'</span>
    solver=<span class="str">'adam'</span>,                  <span class="cm"># 'adam', 'sgd', 'lbfgs'</span>
    max_iter=<span class="num">500</span>,
    learning_rate_init=<span class="num">0.001</span>,
    random_state=<span class="num">42</span>
)
mlp.fit(X_train, y_train)
<span class="builtin">print</span>(<span class="str">f"MLP Accuracy: {accuracy_score(y_test, mlp.predict(X_test)):.4f}"</span>)
<span class="builtin">print</span>(<span class="str">f"Layers: {[coef.shape for coef in mlp.coefs_]}"</span>)`
  }
];


// ===== DATA: Activation Functions =====
const activations = [
  {
    name: 'Linear',
    formula: 'f(x) = x',
    derivative: "f'(x) = 1",
    fn: x => x,
    range: '(−∞, +∞)',
    desc: 'Identity function. Output equals input. Used in the output layer of regression models. Does not introduce non-linearity.',
    pros: ['Simple', 'Output layer for regression'],
    cons: ['No non-linearity', 'Cannot learn complex patterns', 'Stacking linear layers = still linear']
  },
  {
    name: 'Sigmoid',
    formula: 'σ(x) = 1 / (1 + e⁻ˣ)',
    derivative: "σ'(x) = σ(x)(1 − σ(x))",
    fn: x => 1 / (1 + Math.exp(-x)),
    range: '(0, 1)',
    desc: 'Squashes input to (0,1) range. Historically popular but suffers from vanishing gradients. Mainly used in binary classification output and gates in LSTMs.',
    pros: ['Output interpretable as probability', 'Smooth gradient'],
    cons: ['Vanishing gradient', 'Outputs not zero-centered', 'Computationally expensive (exp)']
  },
  {
    name: 'Tanh',
    formula: 'tanh(x) = (eˣ − e⁻ˣ) / (eˣ + e⁻ˣ)',
    derivative: "tanh'(x) = 1 − tanh²(x)",
    fn: x => Math.tanh(x),
    range: '(−1, +1)',
    desc: 'Similar to Sigmoid but zero-centered (output range −1 to 1). Preferred over Sigmoid in hidden layers. Still suffers from vanishing gradients at extremes.',
    pros: ['Zero-centered output', 'Stronger gradients than sigmoid'],
    cons: ['Vanishing gradient at extremes', 'Computationally expensive']
  },
  {
    name: 'ReLU',
    formula: 'f(x) = max(0, x)',
    derivative: "f'(x) = 1 if x > 0, else 0",
    fn: x => Math.max(0, x),
    range: '[0, +∞)',
    desc: 'Most widely used activation. Computationally efficient and solves vanishing gradient for positive values. Can cause "dying neurons" where neurons output 0 for all inputs.',
    pros: ['Fast', 'Solves vanishing gradient (positive side)', 'Sparse activation'],
    cons: ['Dying ReLU problem', 'Not zero-centered', 'Unbounded output']
  },
  {
    name: 'Leaky ReLU',
    formula: 'f(x) = x if x > 0, else αx (α=0.01)',
    derivative: "f'(x) = 1 if x > 0, else α",
    fn: x => x > 0 ? x : 0.01 * x,
    range: '(−∞, +∞)',
    desc: 'Fixes the dying ReLU problem by allowing a small gradient (α) for negative inputs. Parametric ReLU (PReLU) learns α during training.',
    pros: ['Prevents dying neurons', 'Fast computation'],
    cons: ['α is a hyperparameter', 'Results inconsistent vs ReLU']
  },
  {
    name: 'ELU',
    formula: 'f(x) = x if x > 0, else α(eˣ − 1)',
    derivative: "f'(x) = 1 if x > 0, else f(x) + α",
    fn: x => x > 0 ? x : 1.0 * (Math.exp(x) - 1),
    range: '(−α, +∞)',
    desc: 'Exponential Linear Unit — smooth for negative inputs, producing mean activations closer to zero. Combines benefits of ReLU with zero-centered outputs.',
    pros: ['Zero-centered', 'Smooth gradient', 'Robust to noise'],
    cons: ['Computationally expensive (exp)', 'α is a hyperparameter']
  },
  {
    name: 'Swish / SiLU',
    formula: 'f(x) = x · σ(x) = x / (1 + e⁻ˣ)',
    derivative: "f'(x) = f(x) + σ(x)(1 − f(x))",
    fn: x => x / (1 + Math.exp(-x)),
    range: '(≈−0.28, +∞)',
    desc: 'Self-gated activation discovered by Google. Smooth, non-monotonic. Consistently outperforms ReLU on deep networks. Used in EfficientNet, GPT models.',
    pros: ['Outperforms ReLU on deep nets', 'Smooth & differentiable', 'Self-gated'],
    cons: ['Slightly more expensive than ReLU', 'Relatively newer']
  },
  {
    name: 'Softmax',
    formula: 'softmax(xᵢ) = eˣⁱ / Σⱼ eˣʲ',
    derivative: "∂sᵢ/∂xⱼ = sᵢ(δᵢⱼ − sⱼ)",
    fn: x => 1 / (1 + Math.exp(-x)),  // simplified for single value plot
    range: '(0, 1) — outputs sum to 1',
    desc: 'Converts a vector of raw scores (logits) into a probability distribution. Used as the output activation for multi-class classification. Each output is in (0,1) and all outputs sum to 1.',
    pros: ['Probability distribution', 'Standard for multi-class output'],
    cons: ['Only for output layer', 'Sensitive to outlier logits', 'Not for hidden layers']
  },
  {
    name: 'GELU',
    formula: 'f(x) = x · Φ(x) ≈ 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))',
    derivative: "f'(x) = Φ(x) + x · φ(x)",
    fn: x => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x))),
    range: '(≈−0.17, +∞)',
    desc: 'Gaussian Error Linear Unit — used in BERT, GPT, and most modern transformers. Combines properties of dropout and activation by stochastically zeroing inputs.',
    pros: ['State-of-art in transformers', 'Smooth', 'Stochastic regularization effect'],
    cons: ['Computationally heavier', 'Complex derivative']
  }
];


// ===== DATA: Metrics =====
const metrics = {
  classification: [
    {
      name: 'Accuracy',
      formula: 'Accuracy = (TP + TN) / (TP + TN + FP + FN)',
      desc: 'Proportion of correct predictions out of total predictions. Simple but misleading for imbalanced datasets.',
      code: `from sklearn.metrics import accuracy_score\naccuracy_score(y_true, y_pred)`,
      when: '⚠️ Use only when classes are balanced. For imbalanced data, prefer Precision/Recall/F1.'
    },
    {
      name: 'Precision',
      formula: 'Precision = TP / (TP + FP)',
      desc: 'Of all positive predictions, how many were actually positive? High precision = few false positives. Important when the cost of false positives is high (e.g., spam detection).',
      code: `from sklearn.metrics import precision_score\nprecision_score(y_true, y_pred, average='binary')  # 'macro', 'micro', 'weighted'`,
      when: '✅ When false positives are costly (spam filter, user alerts). "Of what I predicted positive, how many are truly positive?"'
    },
    {
      name: 'Recall (Sensitivity / TPR)',
      formula: 'Recall = TP / (TP + FN)',
      desc: 'Of all actual positives, how many did the model correctly identify? High recall = few missed positives. Critical in medical diagnosis, fraud detection.',
      code: `from sklearn.metrics import recall_score\nrecall_score(y_true, y_pred, average='binary')`,
      when: '✅ When false negatives are costly (disease detection, fraud). "Of all actual positives, how many did I catch?"'
    },
    {
      name: 'F1-Score',
      formula: 'F1 = 2 × (Precision × Recall) / (Precision + Recall)',
      desc: 'Harmonic mean of Precision and Recall. Balances both metrics. F1 = 1 is perfect, F1 = 0 is worst. Use when you need a balance between precision and recall.',
      code: `from sklearn.metrics import f1_score\nf1_score(y_true, y_pred, average='binary')  # 'macro', 'weighted'`,
      when: '✅ When both false positives and false negatives are important. Standard for imbalanced classification.'
    },
    {
      name: 'Confusion Matrix',
      formula: '[[TN, FP], [FN, TP]]',
      desc: 'A matrix showing actual vs predicted classifications. Rows = actual labels, columns = predicted. Gives complete picture of TP, TN, FP, FN counts.',
      code: `from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay\ncm = confusion_matrix(y_true, y_pred)\nConfusionMatrixDisplay(cm).plot()`,
      when: '✅ Always compute to understand error patterns — which classes are being confused with which.'
    },
    {
      name: 'ROC-AUC (Area Under ROC Curve)',
      formula: 'AUC = Area under TPR vs FPR curve  |  TPR = TP/(TP+FN), FPR = FP/(FP+TN)',
      desc: 'Measures the model\'s ability to discriminate between classes across all thresholds. AUC = 1.0 is perfect, AUC = 0.5 is random. Threshold-independent metric.',
      code: `from sklearn.metrics import roc_auc_score, roc_curve\nauc = roc_auc_score(y_true, y_pred_proba)\nfpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)`,
      when: '✅ When you need threshold-independent evaluation. Standard for comparing models. Use predicted probabilities, not hard labels.'
    },
    {
      name: 'Precision-Recall AUC (PR-AUC)',
      formula: 'AUC of Precision vs Recall curve',
      desc: 'More informative than ROC-AUC for heavily imbalanced datasets. Focuses on performance of the positive (minority) class.',
      code: `from sklearn.metrics import average_precision_score, precision_recall_curve\npr_auc = average_precision_score(y_true, y_pred_proba)\nprecision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)`,
      when: '✅ Preferred over ROC-AUC when dealing with severe class imbalance (e.g., fraud detection, rare disease).'
    },
    {
      name: 'Log Loss (Cross-Entropy)',
      formula: 'LogLoss = -(1/n) Σ [yᵢ log(pᵢ) + (1-yᵢ) log(1-pᵢ)]',
      desc: 'Measures the uncertainty of predictions by penalizing confident wrong predictions heavily. Lower is better. Used as the loss function for logistic regression and neural networks.',
      code: `from sklearn.metrics import log_loss\nlog_loss(y_true, y_pred_proba)`,
      when: '✅ When you care about the quality of predicted probabilities, not just the class labels.'
    },
    {
      name: 'Cohen\'s Kappa',
      formula: 'κ = (p₀ − pₑ) / (1 − pₑ)',
      desc: 'Measures agreement between predictions and actual, accounting for chance agreement. κ=1 is perfect, κ=0 is no better than chance, κ<0 is worse than chance.',
      code: `from sklearn.metrics import cohen_kappa_score\ncohen_kappa_score(y_true, y_pred)`,
      when: '✅ When classes are imbalanced and you want a metric that accounts for chance agreement. Also used for inter-rater reliability.'
    },
    {
      name: 'Matthews Correlation Coefficient (MCC)',
      formula: 'MCC = (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))',
      desc: 'A balanced measure that considers all four confusion matrix values. Range: [-1, +1]. +1 = perfect, 0 = random, -1 = total disagreement. Considered the most informative single metric for binary classification.',
      code: `from sklearn.metrics import matthews_corrcoef\nmatthews_corrcoef(y_true, y_pred)`,
      when: '✅ Best single metric for imbalanced binary classification. Used in bioinformatics and competitions.'
    }
  ],
  regression: [
    {
      name: 'Mean Squared Error (MSE)',
      formula: 'MSE = (1/n) Σ (yᵢ − ŷᵢ)²',
      desc: 'Average of squared differences between actual and predicted values. Penalizes large errors more heavily due to squaring. Most commonly used loss function for regression.',
      code: `from sklearn.metrics import mean_squared_error\nmean_squared_error(y_true, y_pred)`,
      when: '✅ Default loss for regression. Sensitive to outliers (use MAE if outliers are a concern).'
    },
    {
      name: 'Root Mean Squared Error (RMSE)',
      formula: 'RMSE = √MSE = √((1/n) Σ (yᵢ − ŷᵢ)²)',
      desc: 'Square root of MSE — same unit as the target variable, making it more interpretable. Most commonly reported regression metric.',
      code: `from sklearn.metrics import root_mean_squared_error  # sklearn >= 1.4\n# Or: np.sqrt(mean_squared_error(y_true, y_pred))`,
      when: '✅ When you want interpretable error in the same unit as the target. Standard reporting metric.'
    },
    {
      name: 'Mean Absolute Error (MAE)',
      formula: 'MAE = (1/n) Σ |yᵢ − ŷᵢ|',
      desc: 'Average of absolute differences. More robust to outliers than MSE. Linear penalty instead of quadratic.',
      code: `from sklearn.metrics import mean_absolute_error\nmean_absolute_error(y_true, y_pred)`,
      when: '✅ When outliers exist and you want a robust metric. When all errors should be treated equally.'
    },
    {
      name: 'Mean Absolute Percentage Error (MAPE)',
      formula: 'MAPE = (100/n) Σ |yᵢ − ŷᵢ| / |yᵢ|',
      desc: 'Percentage-based error metric. Easy to interpret ("on average, predictions are X% off"). Undefined when actual = 0.',
      code: `from sklearn.metrics import mean_absolute_percentage_error\nmean_absolute_percentage_error(y_true, y_pred) * 100`,
      when: '✅ When you want percentage-based interpretation. ⚠️ Avoid when actual values contain or are near zero.'
    },
    {
      name: 'R² Score (Coefficient of Determination)',
      formula: 'R² = 1 − (SS_res / SS_tot) = 1 − Σ(yᵢ−ŷᵢ)² / Σ(yᵢ−ȳ)²',
      desc: 'Proportion of variance in y explained by the model. R²=1 is perfect, R²=0 means model is as good as predicting the mean, R²<0 means worse than predicting the mean.',
      code: `from sklearn.metrics import r2_score\nr2_score(y_true, y_pred)`,
      when: '✅ Standard metric for regression. Shows how well the model explains variance compared to a baseline (mean prediction).'
    },
    {
      name: 'Adjusted R²',
      formula: 'Adjusted R² = 1 − ((1−R²)(n−1)) / (n−p−1)  [p = num features]',
      desc: 'Modified R² that penalizes for adding unnecessary features. Increases only if a new feature improves the model more than expected by chance. Useful for feature selection.',
      code: `# Not in sklearn — compute manually:\ndef adjusted_r2(r2, n, p):\n    return 1 - (1 - r2) * (n - 1) / (n - p - 1)`,
      when: '✅ When comparing models with different numbers of features. Prevents overfitting via adding useless features.'
    }
  ],
  clustering: [
    {
      name: 'Silhouette Score',
      formula: 's(i) = (b(i) − a(i)) / max(a(i), b(i))  |  a = intra-cluster dist, b = nearest-cluster dist',
      desc: 'Measures how similar a point is to its own cluster vs. other clusters. Range: [-1, 1]. +1 = well-matched, 0 = on boundary, -1 = misclassified.',
      code: `from sklearn.metrics import silhouette_score\nsilhouette_score(X, labels)`,
      when: '✅ Most widely used clustering metric. Does not require ground truth labels. Use to find optimal K.'
    },
    {
      name: 'Davies-Bouldin Index',
      formula: 'DB = (1/k) Σᵢ maxⱼ≠ᵢ((σᵢ + σⱼ) / d(cᵢ, cⱼ))  [Lower is better]',
      desc: 'Average similarity ratio between each cluster and its most similar cluster. Considers both cluster scatter and inter-cluster distance. Lower = better separation.',
      code: `from sklearn.metrics import davies_bouldin_score\ndavies_bouldin_score(X, labels)`,
      when: '✅ When you want to validate clustering without ground truth. Lower values indicate better clustering.'
    },
    {
      name: 'Calinski-Harabasz Index',
      formula: 'CH = (SSB / (k−1)) / (SSW / (n−k))  [Higher is better]',
      desc: 'Ratio of between-cluster variance to within-cluster variance. Higher = better defined clusters. Also known as Variance Ratio Criterion.',
      code: `from sklearn.metrics import calinski_harabasz_score\ncalinski_harabasz_score(X, labels)`,
      when: '✅ Quick evaluation metric for comparing different K values or clustering methods. Higher means denser, better-separated clusters.'
    },
    {
      name: 'Adjusted Rand Index (ARI)',
      formula: 'ARI = (RI − Expected RI) / (max RI − Expected RI)',
      desc: 'Measures similarity between predicted clusters and ground-truth labels, adjusted for chance. Range: [-1, 1]. 1 = perfect match, 0 = random labeling.',
      code: `from sklearn.metrics import adjusted_rand_score\nadjusted_rand_score(labels_true, labels_pred)`,
      when: '✅ When you have ground truth labels and want to evaluate clustering quality. Chance-adjusted version of Rand Index.'
    }
  ]
};


// ===================================================================
// APP LOGIC
// ===================================================================

document.addEventListener('DOMContentLoaded', () => {
  buildSidebar();
  buildAlgorithms();
  buildActivations();
  buildMetrics();
  buildConcepts();
  buildDeepLearning();

  // Default: show first section
  showSection('algorithms');

  // Tab bar
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      showSection(btn.dataset.section);
    });
  });

  // Mobile menu
  document.querySelector('.menu-toggle')?.addEventListener('click', () => {
    document.querySelector('.sidebar').classList.toggle('open');
    document.querySelector('.sidebar-overlay').classList.toggle('show');
  });
  document.querySelector('.sidebar-overlay')?.addEventListener('click', () => {
    document.querySelector('.sidebar').classList.remove('open');
    document.querySelector('.sidebar-overlay').classList.remove('show');
  });

  // Search
  const searchInput = document.getElementById('search-input');
  if (searchInput) {
    searchInput.addEventListener('input', (e) => {
      const q = e.target.value.toLowerCase();
      filterContent(q);
    });
  }
});

function showSection(id) {
  document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
  document.getElementById(`section-${id}`)?.classList.add('active');

  // Update sidebar active state
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.querySelectorAll(`.nav-item[data-section="${id}"]`).forEach(n => n.classList.add('active'));
}

// ─── Build Sidebar ───
function buildSidebar() {
  const nav = document.getElementById('sidebar-nav');
  const categories = {
    'Supervised Learning': algorithms.filter(a => a.category === 'supervised'),
    'Ensemble Methods': algorithms.filter(a => a.category === 'ensemble'),
    'Unsupervised Learning': algorithms.filter(a => a.category === 'unsupervised'),
    'Deep Learning': algorithms.filter(a => a.category === 'deep'),
  };

  // Main tabs as top nav
  const mainItems = [
    { label: '📊 All Algorithms', section: 'algorithms' },
    { label: '⚡ Activation Functions', section: 'activations' },
    { label: '📐 Evaluation Metrics', section: 'metrics' },
    { label: '🎓 Core Concepts', section: 'concepts' },
    { label: '🧠 Deep Learning', section: 'deeplearning' }
  ];

  mainItems.forEach(item => {
    const el = document.createElement('div');
    el.className = 'nav-item';
    el.dataset.section = item.section;
    el.textContent = item.label;
    el.style.fontWeight = '600';
    el.style.padding = '12px 20px';
    el.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.section === item.section);
      });
      showSection(item.section);
    });
    nav.appendChild(el);
  });

  // Divider
  const div = document.createElement('div');
  div.className = 'divider';
  div.style.margin = '8px 20px';
  nav.appendChild(div);

  // Algorithm categories
  for (const [catName, algos] of Object.entries(categories)) {
    if (algos.length === 0) continue;
    const cat = document.createElement('div');
    cat.className = 'nav-category';

    const title = document.createElement('div');
    title.className = 'nav-category-title';
    title.innerHTML = `${catName} <span class="arrow">▼</span>`;
    title.addEventListener('click', () => cat.classList.toggle('collapsed'));
    cat.appendChild(title);

    const items = document.createElement('div');
    items.className = 'nav-items';
    algos.forEach(algo => {
      const item = document.createElement('div');
      item.className = 'nav-item';
      item.innerHTML = `<span class="dot" style="background:${algo.dot}"></span> ${algo.name}`;
      item.addEventListener('click', () => {
        showSection('algorithms');
        document.querySelectorAll('.tab-btn').forEach(b => {
          b.classList.toggle('active', b.dataset.section === 'algorithms');
        });
        const card = document.getElementById(`algo-${algo.id}`);
        if (card) {
          card.classList.add('expanded');
          card.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      });
      items.appendChild(item);
    });
    cat.appendChild(items);
    nav.appendChild(cat);
  }
}

// ─── Build Algorithm Cards ───
function buildAlgorithms() {
  const container = document.getElementById('algo-container');

  algorithms.forEach(algo => {
    const card = document.createElement('div');
    card.className = 'algo-card';
    card.id = `algo-${algo.id}`;
    card.dataset.name = algo.name.toLowerCase();

    card.innerHTML = `
      <div class="algo-card-header">
        <div class="left">
          <div class="algo-badge ${algo.badge}">${algo.name.split(' ').map(w => w[0]).join('').slice(0,3)}</div>
          <h3>${algo.name}</h3>
        </div>
        <span class="type-tag ${algo.typeTag}">${algo.type}</span>
        <span class="expand-icon">▾</span>
      </div>
      <div class="algo-card-body">
        <div class="info-grid">
          ${Object.entries(algo.info).map(([k,v]) => `
            <div class="info-box">
              <div class="label">${k}</div>
              <div class="value">${v}</div>
            </div>
          `).join('')}
        </div>

        <div class="explanation">
          <h4>📖 Theory & Intuition</h4>
          <p>${algo.theory}</p>
        </div>

        <div class="math-formula">${algo.formula}</div>
        ${algo.costFormula ? `<div class="math-formula">${algo.costFormula}</div>` : ''}

        <div class="explanation">
          <h4>🔑 Key Points</h4>
          <ul>
            ${algo.points.map(p => `<li>${p}</li>`).join('')}
          </ul>
        </div>

        <div class="code-tabs">
          <button class="code-tab active" data-tab="manual-${algo.id}">📝 Manual Implementation</button>
          <button class="code-tab" data-tab="library-${algo.id}">📦 Sklearn / Library</button>
        </div>
        <div class="code-block" id="manual-${algo.id}">
          <button class="copy-btn" onclick="copyCode(this)">Copy</button>
          <pre>${algo.manualCode}</pre>
        </div>
        <div class="code-block hidden" id="library-${algo.id}">
          <button class="copy-btn" onclick="copyCode(this)">Copy</button>
          <pre>${algo.libraryCode}</pre>
        </div>
      </div>
    `;

    // Toggle expand
    card.querySelector('.algo-card-header').addEventListener('click', () => {
      card.classList.toggle('expanded');
    });

    // Code tabs
    card.querySelectorAll('.code-tab').forEach(tab => {
      tab.addEventListener('click', (e) => {
        e.stopPropagation();
        const targetId = tab.dataset.tab;
        card.querySelectorAll('.code-tab').forEach(t => t.classList.remove('active'));
        tab.classList.add('active');
        card.querySelectorAll('.code-block').forEach(b => b.classList.add('hidden'));
        card.querySelector(`#${targetId}`).classList.remove('hidden');
      });
    });

    container.appendChild(card);
  });
}

// ─── Build Activation Cards + Graphs ───
function buildActivations() {
  const container = document.getElementById('activation-container');

  activations.forEach((act, idx) => {
    const card = document.createElement('div');
    card.className = 'activation-card';
    card.dataset.name = act.name.toLowerCase();

    card.innerHTML = `
      <h3>${act.name}</h3>
      <div class="formula">${act.formula}</div>
      <canvas id="activation-canvas-${idx}" width="600" height="360"></canvas>
      <p class="desc">${act.desc}</p>
      <div class="formula" style="margin-top:8px; font-size:0.72rem;">Derivative: ${act.derivative}</div>
      <div style="font-size:0.75rem; color:var(--text-muted); margin-top:6px;">Range: ${act.range}</div>
      <div class="props">
        ${act.pros.map(p => `<span class="prop-tag">✓ ${p}</span>`).join('')}
        ${act.cons.map(c => `<span class="prop-tag con">✗ ${c}</span>`).join('')}
      </div>
    `;
    container.appendChild(card);

    // Draw graph after DOM insertion
    requestAnimationFrame(() => drawActivationGraph(idx, act.fn, act.name));
  });
}

function drawActivationGraph(idx, fn, name) {
  const canvas = document.getElementById(`activation-canvas-${idx}`);
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;

  // Background
  ctx.fillStyle = 'rgba(0, 0, 0, 0.25)';
  ctx.fillRect(0, 0, W, H);

  const padX = 40, padY = 30;
  const plotW = W - 2 * padX;
  const plotH = H - 2 * padY;
  const xMin = -6, xMax = 6;
  const yMin = -2, yMax = 2;

  function toCanvasX(x) { return padX + ((x - xMin) / (xMax - xMin)) * plotW; }
  function toCanvasY(y) { return padY + plotH - ((y - yMin) / (yMax - yMin)) * plotH; }

  // Grid
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  for (let x = Math.ceil(xMin); x <= xMax; x++) {
    ctx.beginPath();
    ctx.moveTo(toCanvasX(x), padY);
    ctx.lineTo(toCanvasX(x), padY + plotH);
    ctx.stroke();
  }
  for (let y = Math.ceil(yMin); y <= yMax; y++) {
    ctx.beginPath();
    ctx.moveTo(padX, toCanvasY(y));
    ctx.lineTo(padX + plotW, toCanvasY(y));
    ctx.stroke();
  }

  // Axes
  ctx.strokeStyle = 'rgba(255,255,255,0.25)';
  ctx.lineWidth = 1.5;
  // X axis
  ctx.beginPath();
  ctx.moveTo(padX, toCanvasY(0));
  ctx.lineTo(padX + plotW, toCanvasY(0));
  ctx.stroke();
  // Y axis
  ctx.beginPath();
  ctx.moveTo(toCanvasX(0), padY);
  ctx.lineTo(toCanvasX(0), padY + plotH);
  ctx.stroke();

  // Axis labels
  ctx.fillStyle = 'rgba(255,255,255,0.35)';
  ctx.font = '10px Inter, sans-serif';
  ctx.textAlign = 'center';
  for (let x = Math.ceil(xMin); x <= xMax; x += 2) {
    ctx.fillText(x, toCanvasX(x), toCanvasY(0) + 14);
  }
  ctx.textAlign = 'right';
  for (let y = Math.ceil(yMin); y <= yMax; y++) {
    if (y !== 0) ctx.fillText(y, toCanvasX(0) - 6, toCanvasY(y) + 3);
  }

  // Plot function
  const gradient = ctx.createLinearGradient(padX, 0, padX + plotW, 0);
  gradient.addColorStop(0, '#3b82f6');
  gradient.addColorStop(0.5, '#8b5cf6');
  gradient.addColorStop(1, '#ec4899');

  ctx.strokeStyle = gradient;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  let first = true;
  const step = (xMax - xMin) / 500;
  for (let x = xMin; x <= xMax; x += step) {
    let y = fn(x);
    y = Math.max(yMin, Math.min(yMax, y));
    const cx = toCanvasX(x);
    const cy = toCanvasY(y);
    if (first) { ctx.moveTo(cx, cy); first = false; }
    else ctx.lineTo(cx, cy);
  }
  ctx.stroke();

  // Glow effect
  ctx.strokeStyle = gradient;
  ctx.lineWidth = 6;
  ctx.globalAlpha = 0.15;
  ctx.beginPath();
  first = true;
  for (let x = xMin; x <= xMax; x += step) {
    let y = fn(x);
    y = Math.max(yMin, Math.min(yMax, y));
    const cx = toCanvasX(x);
    const cy = toCanvasY(y);
    if (first) { ctx.moveTo(cx, cy); first = false; }
    else ctx.lineTo(cx, cy);
  }
  ctx.stroke();
  ctx.globalAlpha = 1.0;
}

// ─── Build Metrics ───
function buildMetrics() {
  const container = document.getElementById('metrics-container');

  const categories = [
    { key: 'classification', title: '📊 Classification Metrics', icon: '🎯' },
    { key: 'regression', title: '📈 Regression Metrics', icon: '📉' },
    { key: 'clustering', title: '🔗 Clustering Metrics', icon: '🧩' }
  ];

  categories.forEach(cat => {
    const section = document.createElement('div');
    section.className = 'metrics-category';
    section.innerHTML = `<h3>${cat.title}</h3>`;

    metrics[cat.key].forEach(m => {
      const card = document.createElement('div');
      card.className = 'metric-card';
      card.dataset.name = m.name.toLowerCase();
      card.innerHTML = `
        <h4>${m.name}</h4>
        <div class="math-formula" style="text-align:left;">${m.formula}</div>
        <p>${m.desc}</p>
        <div class="code-block" style="border:1px solid var(--border-color); border-radius:var(--radius-sm); margin-top:10px;">
          <button class="copy-btn" onclick="copyCode(this)" style="opacity:1;">Copy</button>
          <pre style="font-size:0.76rem;">${m.code}</pre>
        </div>
        <div class="when-to-use">${m.when}</div>
      `;
      section.appendChild(card);
    });

    container.appendChild(section);
  });
}

// ─── Copy Code ───
function copyCode(btn) {
  const pre = btn.parentElement.querySelector('pre');
  const text = pre.innerText;
  navigator.clipboard.writeText(text).then(() => {
    btn.textContent = 'Copied!';
    setTimeout(() => btn.textContent = 'Copy', 2000);
  });
}

// ─── Search / Filter ───
function filterContent(query) {
  if (!query) {
    document.querySelectorAll('.algo-card, .activation-card, .metric-card, .concept-card, .dl-card').forEach(el => {
      el.style.display = '';
    });
    return;
  }

  document.querySelectorAll('.algo-card:not(.concept-card):not(.dl-card)').forEach(card => {
    card.style.display = card.dataset.name?.includes(query) ? '' : 'none';
  });
  document.querySelectorAll('.activation-card').forEach(card => {
    card.style.display = card.dataset.name?.includes(query) ? '' : 'none';
  });
  document.querySelectorAll('.metric-card').forEach(card => {
    card.style.display = card.dataset.name?.includes(query) ? '' : 'none';
  });
  document.querySelectorAll('.concept-card').forEach(card => {
    card.style.display = card.dataset.name?.includes(query) ? '' : 'none';
  });
  document.querySelectorAll('.dl-card').forEach(card => {
    card.style.display = card.dataset.name?.includes(query) ? '' : 'none';
  });
}

// ===================================================================
// DATA: ML CONCEPTS
// ===================================================================
const concepts = [
  {
    id: 'bias-variance',
    icon: '⚖️',
    title: 'Bias-Variance Tradeoff',
    color: '#3b82f6',
    theory: `<b>Bias</b> is the error from wrong assumptions in the model (underfitting). <b>Variance</b> is the error from sensitivity to small fluctuations in training data (overfitting). The goal is to minimize <b>Total Error = Bias² + Variance + Irreducible Error</b>.`,
    points: [
      '<b>High Bias</b>: Model is too simple → underfitting → poor on train AND test',
      '<b>High Variance</b>: Model is too complex → overfitting → great on train, poor on test',
      'Linear Regression = High bias, low variance',
      'Decision Tree (deep) = Low bias, high variance',
      'Random Forest reduces variance via averaging (bagging)',
      'Regularization reduces variance at the cost of slightly increased bias',
      'Cross-validation helps diagnose: if train ≫ test score → high variance'
    ],
    code: `# Diagnosing Bias vs Variance\nfrom sklearn.model_selection import learning_curve\nimport numpy as np\n\ntrain_sizes, train_scores, val_scores = learning_curve(\n    estimator=model,\n    X=X, y=y,\n    train_sizes=np.linspace(0.1, 1.0, 10),\n    cv=5, scoring='accuracy'\n)\n\n# If both curves are low → High Bias (underfitting)\n# If train high, val low → High Variance (overfitting)\n# If both converge high → Good fit\nprint(f"Train: {train_scores.mean(axis=1)}")\nprint(f"Val:   {val_scores.mean(axis=1)}")`
  },
  {
    id: 'overfitting-underfitting',
    icon: '📉',
    title: 'Overfitting vs Underfitting',
    color: '#ef4444',
    theory: `<b>Overfitting</b>: Model memorizes training data including noise → fails on new data. <b>Underfitting</b>: Model is too simple to capture the underlying pattern → poor performance everywhere.`,
    points: [
      '<b>Signs of Overfitting</b>: High training accuracy, low test accuracy, large gap between them',
      '<b>Signs of Underfitting</b>: Low accuracy on both training and test sets',
      '<b>Fix Overfitting</b>: More data, regularization (L1/L2), dropout, early stopping, simpler model, feature selection, cross-validation',
      '<b>Fix Underfitting</b>: More features, more complex model, less regularization, polynomial features, ensemble methods',
      'Validation curve: accuracy vs hyperparameter value helps find sweet spot',
      'The "sweet spot" balances model complexity: complex enough to learn patterns, simple enough to generalize'
    ],
    code: `# Detecting Overfitting\nfrom sklearn.model_selection import cross_val_score\n\n# Train score vs Test score comparison\ntrain_score = model.score(X_train, y_train)\ntest_score = model.score(X_test, y_test)\nprint(f"Train: {train_score:.4f}, Test: {test_score:.4f}")\nprint(f"Gap: {train_score - test_score:.4f}")  # Large gap = overfitting\n\n# Cross-validation for robust estimate\ncv_scores = cross_val_score(model, X, y, cv=5)\nprint(f"CV: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")\n# High std = high variance (overfitting)`
  },
  {
    id: 'cross-validation',
    icon: '🔄',
    title: 'Cross-Validation Techniques',
    color: '#8b5cf6',
    theory: `Cross-validation provides a more reliable estimate of model performance by training and evaluating on different subsets of data. It helps detect overfitting and gives a measure of how the model generalizes.`,
    points: [
      '<b>K-Fold CV</b>: Split data into K folds, train on K-1, test on 1, rotate K times',
      '<b>Stratified K-Fold</b>: Preserves class ratio in each fold — MUST use for imbalanced data',
      '<b>Leave-One-Out (LOOCV)</b>: K = n — expensive but low bias, high variance estimate',
      '<b>Time Series Split</b>: For temporal data — train on past, test on future (no leakage!)',
      '<b>Repeated K-Fold</b>: Repeat K-fold multiple times with different splits for stability',
      '<b>Group K-Fold</b>: Ensures all samples from same group (e.g., patient) stay together',
      'Rule of thumb: K=5 or K=10 works well for most cases'
    ],
    code: `from sklearn.model_selection import (\n    KFold, StratifiedKFold, LeaveOneOut,\n    TimeSeriesSplit, cross_val_score, cross_validate\n)\n\n# Standard K-Fold\nkf = KFold(n_splits=5, shuffle=True, random_state=42)\nscores = cross_val_score(model, X, y, cv=kf, scoring='accuracy')\nprint(f"K-Fold: {scores.mean():.4f} ± {scores.std():.4f}")\n\n# Stratified K-Fold (for classification)\nskf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\nscores = cross_val_score(model, X, y, cv=skf)\n\n# Time Series Split\ntscv = TimeSeriesSplit(n_splits=5)\nscores = cross_val_score(model, X, y, cv=tscv)\n\n# Multiple metrics at once\nresults = cross_validate(model, X, y, cv=5,\n    scoring=['accuracy', 'f1', 'roc_auc'],\n    return_train_score=True\n)`
  },
  {
    id: 'feature-scaling',
    icon: '📏',
    title: 'Feature Scaling & Normalization',
    color: '#06b6d4',
    theory: `Feature scaling ensures all features are on a similar scale, which is critical for distance-based algorithms (KNN, SVM) and gradient-based optimization (Neural Networks, Logistic Regression). Tree-based models do NOT need scaling.`,
    points: [
      '<b>StandardScaler (Z-score)</b>: x\' = (x − μ) / σ → mean=0, std=1. Best for normally distributed data.',
      '<b>MinMaxScaler</b>: x\' = (x − min) / (max − min) → range [0,1]. Good for bounded features.',
      '<b>RobustScaler</b>: Uses median and IQR instead of mean/std → robust to outliers',
      '<b>MaxAbsScaler</b>: x\' = x / max(|x|) → range [-1,1]. Good for sparse data.',
      '<b>Log Transform</b>: log(1 + x) → reduces right skewness. Common for monetary values.',
      '<b>MUST scale for</b>: KNN, SVM, Linear/Logistic Regression, Neural Networks, PCA',
      '<b>NOT needed for</b>: Decision Trees, Random Forest, XGBoost, CatBoost',
      '⚠️ Always fit scaler on TRAINING data only, then transform both train and test!'
    ],
    code: `from sklearn.preprocessing import (\n    StandardScaler, MinMaxScaler, RobustScaler,\n    MaxAbsScaler, PowerTransformer\n)\nimport numpy as np\n\n# ⚠️ CRITICAL: Fit on train, transform both\nscaler = StandardScaler()\nX_train_scaled = scaler.fit_transform(X_train)  # fit + transform\nX_test_scaled = scaler.transform(X_test)        # transform only!\n\n# MinMax (0 to 1)\nmm = MinMaxScaler(feature_range=(0, 1))\nX_train_mm = mm.fit_transform(X_train)\n\n# Robust (outlier-resistant)\nrob = RobustScaler()\nX_train_rob = rob.fit_transform(X_train)\n\n# Log transform for skewed features\nX_train['amount_log'] = np.log1p(X_train['amount'])\n\n# Power Transform (Box-Cox / Yeo-Johnson)\npt = PowerTransformer(method='yeo-johnson')\nX_train_pt = pt.fit_transform(X_train)`
  },
  {
    id: 'feature-encoding',
    icon: '🏷️',
    title: 'Categorical Feature Encoding',
    color: '#f59e0b',
    theory: `ML models need numerical inputs. Categorical features must be encoded. The right encoding method depends on the nature of the feature (ordinal vs nominal) and the algorithm used.`,
    points: [
      '<b>Label Encoding</b>: Assigns integer (0, 1, 2...). Use ONLY for ordinal features (low, medium, high)',
      '<b>One-Hot Encoding</b>: Creates binary columns per category. Use for nominal features (color, city)',
      '<b>Ordinal Encoding</b>: Like label encoding but with explicit ordering',
      '<b>Target Encoding</b>: Replace category with mean of target. Powerful but prone to overfitting (use CV fold-based)',
      '<b>Frequency Encoding</b>: Replace with count/frequency of each category',
      '<b>Binary Encoding</b>: Binary representation of integer encoding — reduces dimensionality vs one-hot',
      '⚠️ One-hot with many categories → high dimensionality. Consider target/frequency encoding instead',
      'Tree-based models (CatBoost, LightGBM) can handle categoricals natively'
    ],
    code: `from sklearn.preprocessing import (\n    LabelEncoder, OneHotEncoder, OrdinalEncoder\n)\nimport pandas as pd\n\n# Label Encoding (ordinal features)\nle = LabelEncoder()\ndf['size_encoded'] = le.fit_transform(df['size'])  # S→0, M→1, L→2\n\n# One-Hot Encoding (nominal features)\ndf_encoded = pd.get_dummies(df, columns=['color'], drop_first=True)\n# Or with sklearn:\nohe = OneHotEncoder(sparse_output=False, drop='first')\nX_encoded = ohe.fit_transform(df[['color']])\n\n# Ordinal Encoding (explicit order)\nord_enc = OrdinalEncoder(categories=[['low', 'medium', 'high']])\ndf['priority_enc'] = ord_enc.fit_transform(df[['priority']])\n\n# Target Encoding (mean of target per category)\ntarget_means = df.groupby('city')['price'].mean()\ndf['city_target'] = df['city'].map(target_means)\n\n# Frequency Encoding\nfreq = df['city'].value_counts(normalize=True)\ndf['city_freq'] = df['city'].map(freq)`
  },
  {
    id: 'missing-values',
    icon: '❓',
    title: 'Handling Missing Values',
    color: '#10b981',
    theory: `Missing data is ubiquitous. The strategy depends on the amount of missingness, the pattern (MCAR, MAR, MNAR), and the algorithm. Some models handle missing values natively (XGBoost, CatBoost, LightGBM).`,
    points: [
      '<b>Drop rows</b>: Only when very few rows have missing values (< 5%)',
      '<b>Drop columns</b>: When > 50-70% of a column is missing',
      '<b>Mean/Median imputation</b>: Simple, fast. Median is robust to outliers.',
      '<b>Mode imputation</b>: For categorical features',
      '<b>KNN Imputer</b>: Uses K nearest neighbors to estimate missing values',
      '<b>Iterative Imputer (MICE)</b>: Models each feature as a function of others — most sophisticated',
      '<b>Add indicator column</b>: Create binary column "is_missing" to let model learn missingness pattern',
      'XGBoost, LightGBM, CatBoost handle missing values natively — no imputation needed!'
    ],
    code: `import pandas as pd\nfrom sklearn.impute import SimpleImputer, KNNImputer\n\n# Check missing values\nprint(df.isnull().sum())\nprint(df.isnull().mean() * 100)  # Percentage\n\n# Simple Imputation\nimp_mean = SimpleImputer(strategy='mean')     # numerical\nimp_median = SimpleImputer(strategy='median') # numerical (robust)\nimp_mode = SimpleImputer(strategy='most_frequent')  # categorical\nX_imputed = imp_median.fit_transform(X_train)\n\n# KNN Imputer\nknn_imp = KNNImputer(n_neighbors=5)\nX_knn = knn_imp.fit_transform(X_train)\n\n# Add missing indicator\nfrom sklearn.impute import MissingIndicator\nindicator = MissingIndicator()\nmissing_flags = indicator.fit_transform(X_train)\n\n# Pandas fillna\ndf['age'].fillna(df['age'].median(), inplace=True)\ndf['city'].fillna(df['city'].mode()[0], inplace=True)`
  },
  {
    id: 'feature-selection',
    icon: '🎯',
    title: 'Feature Selection Methods',
    color: '#ec4899',
    theory: `Feature selection removes irrelevant/redundant features to reduce overfitting, improve speed, and increase interpretability. Three categories: <b>Filter</b> (statistical tests), <b>Wrapper</b> (model-based search), <b>Embedded</b> (built into algorithm).`,
    points: [
      '<b>Filter Methods</b>: Chi-square, ANOVA F-test, Mutual Information, Correlation matrix — fast, model-independent',
      '<b>Wrapper Methods</b>: Forward/Backward Selection, RFE — uses model performance, computationally expensive',
      '<b>Embedded Methods</b>: Lasso (L1), Tree feature importance, ElasticNet — built into training',
      '<b>Correlation heatmap</b>: Remove features with |correlation| > 0.9 between each other',
      '<b>Variance Threshold</b>: Remove features with near-zero variance (constant or near-constant)',
      'Best practice: Start with filter → refine with embedded → final check with wrapper',
      'More features ≠ better model (curse of dimensionality)'
    ],
    code: `from sklearn.feature_selection import (\n    SelectKBest, f_classif, mutual_info_classif,\n    RFE, VarianceThreshold\n)\nfrom sklearn.ensemble import RandomForestClassifier\n\n# 1. Variance Threshold (remove constant features)\nsel = VarianceThreshold(threshold=0.01)\nX_var = sel.fit_transform(X)\n\n# 2. Filter: Select K Best (ANOVA F-test)\nselector = SelectKBest(score_func=f_classif, k=10)\nX_selected = selector.fit_transform(X, y)\nprint("Selected features:", selector.get_support(indices=True))\n\n# 3. Mutual Information (non-linear relationships)\nmi = mutual_info_classif(X, y)\nprint("MI scores:", mi)\n\n# 4. Wrapper: Recursive Feature Elimination\nrfe = RFE(estimator=RandomForestClassifier(), n_features_to_select=10)\nrfe.fit(X, y)\nprint("RFE ranking:", rfe.ranking_)\n\n# 5. Embedded: Tree importance\nrf = RandomForestClassifier().fit(X, y)\nimportances = rf.feature_importances_\n\n# 6. Correlation (remove highly correlated)\nimport pandas as pd\ncorr = pd.DataFrame(X).corr().abs()\nupper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))\nto_drop = [c for c in upper.columns if any(upper[c] > 0.9)]`
  },
  {
    id: 'hyperparameter-tuning',
    icon: '🔧',
    title: 'Hyperparameter Tuning',
    color: '#8b5cf6',
    theory: `Hyperparameters are set before training (e.g., learning rate, max_depth, C). <b>Grid Search</b> tries all combinations. <b>Random Search</b> samples randomly (more efficient). <b>Bayesian Optimization</b> uses prior results to guide the search intelligently.`,
    points: [
      '<b>Grid Search</b>: Exhaustive search over all combinations — guaranteed to find best in grid, but slow',
      '<b>Random Search</b>: Random sampling — often finds good results faster than grid search',
      '<b>Bayesian Optimization (Optuna)</b>: Builds probabilistic model, focuses on promising regions',
      '<b>Halving Grid/Random Search</b>: Progressively eliminates poor candidates — very efficient',
      'Always use cross-validation inside the search (GridSearchCV, not just GridSearch)',
      'Common hyperparameters: learning_rate, n_estimators, max_depth, C, gamma, min_samples_split',
      'Tip: Start with RandomSearch for rough area, then GridSearch for fine-tuning'
    ],
    code: `from sklearn.model_selection import (\n    GridSearchCV, RandomizedSearchCV\n)\nfrom sklearn.ensemble import RandomForestClassifier\nimport numpy as np\n\n# Grid Search\nparam_grid = {\n    'n_estimators': [100, 200, 300],\n    'max_depth': [5, 10, 15, None],\n    'min_samples_split': [2, 5, 10],\n    'max_features': ['sqrt', 'log2']\n}\ngrid = GridSearchCV(\n    RandomForestClassifier(), param_grid,\n    cv=5, scoring='f1', n_jobs=-1, verbose=1\n)\ngrid.fit(X_train, y_train)\nprint(f"Best params: {grid.best_params_}")\nprint(f"Best score: {grid.best_score_:.4f}")\n\n# Random Search (faster)\nfrom scipy.stats import randint, uniform\nparam_dist = {\n    'n_estimators': randint(50, 500),\n    'max_depth': randint(3, 20),\n    'min_samples_split': randint(2, 20),\n    'learning_rate': uniform(0.01, 0.3)\n}\nrandom_search = RandomizedSearchCV(\n    model, param_dist, n_iter=100, cv=5, random_state=42\n)\n\n# Optuna (Bayesian)\n# import optuna\n# def objective(trial):\n#     lr = trial.suggest_float('lr', 1e-4, 1e-1, log=True)\n#     depth = trial.suggest_int('max_depth', 3, 15)\n#     ...\n# study = optuna.create_study(direction='maximize')\n# study.optimize(objective, n_trials=100)`
  },
  {
    id: 'regularization',
    icon: '🛡️',
    title: 'Regularization Techniques',
    color: '#ef4444',
    theory: `Regularization adds a penalty to the loss function to discourage overly complex models. It constrains or shrinks model parameters, reducing variance and preventing overfitting.`,
    points: [
      '<b>L1 (Lasso)</b>: Adds |w| penalty → drives some weights to exactly 0 → feature selection',
      '<b>L2 (Ridge)</b>: Adds w² penalty → shrinks all weights uniformly → weight decay',
      '<b>ElasticNet</b>: L1 + L2 combined → gets both sparsity and stability',
      '<b>Dropout</b>: Randomly zeros neurons during training → prevents co-adaptation (neural networks)',
      '<b>Early Stopping</b>: Stop training when validation loss starts increasing',
      '<b>Batch Normalization</b>: Normalizes layer inputs → acts as mild regularizer + speeds training',
      '<b>Data Augmentation</b>: Increases effective dataset size → reduces overfitting (images, text)',
      '<b>Max Norm Constraint</b>: Clips weights if ||w|| > c — used in NNs',
      'Stronger regularization → more bias, less variance (the tradeoff!)'
    ],
    code: `# L1 / L2 / ElasticNet\nfrom sklearn.linear_model import Ridge, Lasso, ElasticNet, LogisticRegression\n\nridge = Ridge(alpha=1.0)           # L2\nlasso = Lasso(alpha=0.1)           # L1\nenet = ElasticNet(alpha=0.1, l1_ratio=0.5)  # L1+L2\n\n# Logistic with regularization\nlog_l1 = LogisticRegression(penalty='l1', C=0.1, solver='saga')\nlog_l2 = LogisticRegression(penalty='l2', C=1.0)\n\n# Neural Network (PyTorch example)\n# optimizer = torch.optim.Adam(model.parameters(),\n#     lr=0.001, weight_decay=1e-4)  # L2 regularization\n\n# Early Stopping (sklearn)\nfrom sklearn.neural_network import MLPClassifier\nmlp = MLPClassifier(early_stopping=True,\n    validation_fraction=0.1, n_iter_no_change=10)\n\n# XGBoost regularization\nimport xgboost as xgb\nxgb_model = xgb.XGBClassifier(\n    reg_alpha=0.1,   # L1\n    reg_lambda=1.0,  # L2\n    max_depth=5,     # Complexity control\n    min_child_weight=3\n)`
  },
  {
    id: 'ensemble-theory',
    icon: '🤝',
    title: 'Ensemble Methods: Bagging vs Boosting vs Stacking',
    color: '#10b981',
    theory: `Ensemble methods combine multiple models to produce a stronger learner. <b>Bagging</b> reduces variance (parallel, independent models). <b>Boosting</b> reduces bias (sequential, error-correcting). <b>Stacking</b> uses a meta-learner on top of base models.`,
    points: [
      '<b>Bagging</b>: Bootstrap samples → train models in parallel → average/vote. Ex: Random Forest',
      '<b>Boosting</b>: Train sequentially, each model corrects previous errors. Ex: XGBoost, AdaBoost',
      '<b>Stacking</b>: Train diverse base models → use their predictions as input to a meta-model',
      '<b>Voting</b>: Hard voting (majority vote) or soft voting (average probabilities)',
      '<b>Blending</b>: Like stacking but uses a holdout set instead of CV for meta-features',
      'Bagging is better when base model has high variance (deep trees)',
      'Boosting is better when base model has high bias (shallow trees/stumps)',
      'Stacking works best with diverse base learners (don\'t stack same model type)'
    ],
    code: `from sklearn.ensemble import (\n    VotingClassifier, StackingClassifier,\n    BaggingClassifier, RandomForestClassifier\n)\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.svm import SVC\nfrom sklearn.tree import DecisionTreeClassifier\n\n# Voting Ensemble\nvoting = VotingClassifier(estimators=[\n    ('rf', RandomForestClassifier(n_estimators=100)),\n    ('svc', SVC(probability=True)),\n    ('lr', LogisticRegression())\n], voting='soft')  # 'hard' for majority vote\nvoting.fit(X_train, y_train)\n\n# Stacking Ensemble\nstacking = StackingClassifier(estimators=[\n    ('rf', RandomForestClassifier()),\n    ('svc', SVC(probability=True)),\n], final_estimator=LogisticRegression())\nstacking.fit(X_train, y_train)\n\n# Bagging (any base estimator)\nbagging = BaggingClassifier(\n    estimator=DecisionTreeClassifier(),\n    n_estimators=50, max_samples=0.8,\n    bootstrap=True, n_jobs=-1\n)\nbagging.fit(X_train, y_train)`
  },
  {
    id: 'class-imbalance',
    icon: '⚖️',
    title: 'Handling Class Imbalance',
    color: '#f59e0b',
    theory: `Class imbalance (e.g., 99% negative, 1% positive) causes models to be biased toward the majority class. Strategies include resampling, cost-sensitive learning, and proper metric selection.`,
    points: [
      '<b>SMOTE</b>: Synthetic Minority Oversampling — creates synthetic minority samples by interpolation',
      '<b>Random Oversampling</b>: Duplicate minority samples (risk of overfitting)',
      '<b>Random Undersampling</b>: Remove majority samples (risk of information loss)',
      '<b>Class Weights</b>: Set class_weight="balanced" → sklearn auto-adjusts loss function',
      '<b>Threshold Tuning</b>: Lower decision threshold to improve recall (e.g., 0.3 instead of 0.5)',
      '<b>Ensemble for Imbalance</b>: BalancedRandomForest, EasyEnsemble',
      '<b>Metrics</b>: NEVER use accuracy! Use F1, PR-AUC, MCC, Recall instead',
      'SMOTE should be applied ONLY on training data, NEVER on test/validation'
    ],
    code: `# Class Weights (built into sklearn)\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.ensemble import RandomForestClassifier\n\n# Auto-balance\nmodel = LogisticRegression(class_weight='balanced')\nmodel = RandomForestClassifier(class_weight='balanced')\n\n# Manual weights\nmodel = LogisticRegression(class_weight={0: 1, 1: 10})  # 10x weight to minority\n\n# SMOTE (install: pip install imbalanced-learn)\nfrom imblearn.over_sampling import SMOTE\nfrom imblearn.under_sampling import RandomUnderSampler\nfrom imblearn.pipeline import Pipeline as ImbPipeline\n\n# Apply SMOTE only on training data!\nsmote = SMOTE(random_state=42)\nX_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)\nprint(f"Before: {np.bincount(y_train)}")\nprint(f"After: {np.bincount(y_train_resampled)}")\n\n# Combined: Over + Undersample\npipeline = ImbPipeline([\n    ('over', SMOTE(sampling_strategy=0.5)),\n    ('under', RandomUnderSampler(sampling_strategy=0.8)),\n    ('model', RandomForestClassifier())\n])\npipeline.fit(X_train, y_train)\n\n# Threshold tuning\ny_proba = model.predict_proba(X_test)[:, 1]\ny_pred_custom = (y_proba >= 0.3).astype(int)  # Lower threshold`
  },
  {
    id: 'gradient-descent',
    icon: '🔻',
    title: 'Gradient Descent & Optimizers',
    color: '#3b82f6',
    theory: `Gradient Descent is the backbone of ML optimization. It iteratively updates parameters in the direction of steepest descent of the loss function. Various optimizers improve speed and convergence.`,
    points: [
      '<b>Batch GD</b>: Uses entire dataset per update → stable but slow for large data',
      '<b>Stochastic GD (SGD)</b>: One sample per update → noisy but fast, can escape local minima',
      '<b>Mini-Batch GD</b>: Uses mini-batch (32-512) → best of both worlds, standard in practice',
      '<b>Momentum</b>: Accumulates velocity from past gradients → faster convergence, less oscillation',
      '<b>RMSprop</b>: Adapts learning rate per parameter using running average of squared gradients',
      '<b>Adam</b>: Momentum + RMSprop combined → most popular optimizer, good default choice',
      '<b>AdaGrad</b>: Adapts LR per parameter (decreasing) → good for sparse data but LR decays too fast',
      '<b>Learning Rate Schedule</b>: Reduce LR over time (StepLR, CosineAnnealing, ReduceOnPlateau)',
      'Adam is the default choice. Try SGD+Momentum if you want to fine-tune for best performance.'
    ],
    code: `# Gradient Descent variants comparison\nimport numpy as np\n\n# Manual Mini-Batch SGD\ndef mini_batch_sgd(X, y, lr=0.01, batch_size=32, epochs=100):\n    n_samples, n_features = X.shape\n    weights = np.zeros(n_features)\n    bias = 0\n\n    for epoch in range(epochs):\n        # Shuffle data\n        indices = np.random.permutation(n_samples)\n        for start in range(0, n_samples, batch_size):\n            batch_idx = indices[start:start + batch_size]\n            X_batch, y_batch = X[batch_idx], y[batch_idx]\n\n            y_pred = X_batch @ weights + bias\n            dw = (1/len(y_batch)) * X_batch.T @ (y_pred - y_batch)\n            db = (1/len(y_batch)) * np.sum(y_pred - y_batch)\n\n            weights -= lr * dw\n            bias -= lr * db\n    return weights, bias\n\n# PyTorch Optimizers\n# optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9)\n# optimizer = torch.optim.Adam(params, lr=0.001)\n# optimizer = torch.optim.RMSprop(params, lr=0.01)\n# scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30)`
  },
  {
    id: 'data-leakage',
    icon: '🚨',
    title: 'Data Leakage & Train-Test Split',
    color: '#ef4444',
    theory: `Data leakage occurs when information from outside the training set influences model training, leading to unrealistically high performance that won't generalize. It's one of the most common and dangerous mistakes in ML.`,
    points: [
      '<b>Target Leakage</b>: Features derived from the target or future information that won\'t exist at prediction time',
      '<b>Train-Test Contamination</b>: Preprocessing (scaling, encoding) fitted on full dataset before splitting',
      '<b>Temporal Leakage</b>: Using future data to predict the past in time-series',
      'ALWAYS split BEFORE any preprocessing, feature engineering, or SMOTE',
      'Use sklearn Pipeline to ensure correct order: preprocess → model in one object',
      'In time-series: train on past, validate on present, test on future — NEVER shuffle!',
      'Feature leakage clue: suspiciously high accuracy (>99%) or a feature with unrealistically high importance'
    ],
    code: `from sklearn.pipeline import Pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.model_selection import train_test_split, cross_val_score\nfrom sklearn.ensemble import RandomForestClassifier\n\n# ❌ WRONG: Scaling before split (LEAKAGE!)\n# scaler.fit_transform(X)  # Fits on ALL data, including test\n# X_train, X_test = train_test_split(X_scaled, ...)\n\n# ✅ CORRECT: Split first, then scale\nX_train, X_test, y_train, y_test = train_test_split(\n    X, y, test_size=0.2, random_state=42, stratify=y\n)\n\n# ✅ BEST: Use Pipeline (prevents leakage automatically)\npipe = Pipeline([\n    ('scaler', StandardScaler()),\n    ('model', RandomForestClassifier())\n])\npipe.fit(X_train, y_train)\nscore = pipe.score(X_test, y_test)\n\n# Pipeline with cross-validation (completely safe)\nscores = cross_val_score(pipe, X, y, cv=5)\nprint(f"CV Score: {scores.mean():.4f} ± {scores.std():.4f}")`
  }
];

// ─── Build Concepts ───
function buildConcepts() {
  const container = document.getElementById('concepts-container');
  if (!container) return;

  concepts.forEach(concept => {
    const card = document.createElement('div');
    card.className = 'algo-card concept-card';
    card.dataset.name = concept.title.toLowerCase();

    card.innerHTML = `
      <div class="algo-card-header">
        <div class="left">
          <div class="algo-badge" style="background:linear-gradient(135deg, ${concept.color}, ${concept.color}dd); font-size:1.1rem;">${concept.icon}</div>
          <h3>${concept.title}</h3>
        </div>
        <span class="expand-icon">▾</span>
      </div>
      <div class="algo-card-body">
        <div class="explanation">
          <h4>📖 Theory</h4>
          <p>${concept.theory}</p>
        </div>

        <div class="explanation">
          <h4>🔑 Key Points & Interview Tips</h4>
          <ul>
            ${concept.points.map(p => `<li>${p}</li>`).join('')}
          </ul>
        </div>

        <div class="code-block" style="border:1px solid var(--border-color); border-radius:var(--radius-sm); margin-top:16px;">
          <button class="copy-btn" onclick="copyCode(this)" style="opacity:1;">Copy</button>
          <pre style="font-size:0.76rem;">${concept.code}</pre>
        </div>
      </div>
    `;

    card.querySelector('.algo-card-header').addEventListener('click', () => {
      card.classList.toggle('expanded');
    });

    container.appendChild(card);
  });
}

// ===================================================================
// DATA: DEEP LEARNING TOPICS
// ===================================================================
const dlTopics = [
  {
    id: 'backpropagation',
    icon: '↩️',
    title: 'Backpropagation & Computational Graphs',
    color: '#3b82f6',
    theory: `Backpropagation computes gradients of the loss w.r.t. each parameter using the <b>chain rule</b> of calculus, applied through the computational graph in reverse (from output to input). This is also called <b>reverse-mode automatic differentiation</b>.`,
    points: [
      '<b>Forward Pass</b>: Compute output layer by layer, store intermediate values (activations)',
      '<b>Backward Pass</b>: Compute ∂L/∂w for each weight using chain rule, propagating from output to input',
      '<b>Chain Rule</b>: ∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w where z=Wx+b, a=σ(z)',
      '<b>Vanishing Gradient</b>: Gradients shrink exponentially in deep networks with Sigmoid/Tanh → use ReLU, ResNets',
      '<b>Exploding Gradient</b>: Gradients grow exponentially → use gradient clipping, proper initialization',
      '<b>Computational Graph</b>: DAG of operations; PyTorch/TensorFlow build this automatically',
      'Every deep learning framework (PyTorch, TF) implements autograd for automatic backprop'
    ],
    code: `import torch\nimport torch.nn as nn\n\n# PyTorch autograd example\nx = torch.tensor([2.0], requires_grad=True)\nw = torch.tensor([3.0], requires_grad=True)\nb = torch.tensor([1.0], requires_grad=True)\n\n# Forward pass\nz = w * x + b        # z = 3*2 + 1 = 7\na = torch.sigmoid(z)  # a = sigmoid(7)\nloss = (a - 1.0)**2   # MSE loss\n\n# Backward pass (computes all gradients)\nloss.backward()\n\nprint(f"dL/dw = {w.grad}")  # Gradient w.r.t. weight\nprint(f"dL/db = {b.grad}")  # Gradient w.r.t. bias\nprint(f"dL/dx = {x.grad}")  # Gradient w.r.t. input\n\n# Gradient Clipping (prevent exploding gradients)\n# torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`
  },
  {
    id: 'cnn',
    icon: '🖼️',
    title: 'Convolutional Neural Networks (CNN)',
    color: '#8b5cf6',
    theory: `CNNs use <b>convolutional layers</b> with learnable filters/kernels to automatically extract spatial features from images. They exploit <b>parameter sharing</b> and <b>spatial locality</b> to drastically reduce parameters compared to fully connected networks.`,
    points: [
      '<b>Conv Layer</b>: Slides learnable kernel over input, computes dot products → feature map',
      '<b>Pooling Layer</b>: Downsamples feature maps (MaxPool, AvgPool) → reduces spatial size & computation',
      '<b>Stride</b>: Step size of kernel movement. Stride=2 halves spatial dimensions.',
      '<b>Padding</b>: Add zeros around input to control output size. "same" padding preserves dimensions.',
      '<b>Output size</b>: (W − F + 2P) / S + 1, where W=input, F=filter, P=padding, S=stride',
      '<b>1x1 Convolutions</b>: Channel-wise mixing, dimensionality reduction (used in Inception, ResNet)',
      '<b>Key Architectures</b>: LeNet → AlexNet → VGG → GoogLeNet/Inception → ResNet → DenseNet → EfficientNet',
      '<b>ResNet</b>: Skip connections (x + F(x)) solve vanishing gradient, enable 100+ layer networks',
      'Modern practice: Use pretrained models (transfer learning) rather than training from scratch'
    ],
    code: `import torch\nimport torch.nn as nn\n\n# CNN Architecture (like a simplified VGG)\nclass CNN(nn.Module):\n    def __init__(self, num_classes=10):\n        super().__init__()\n        self.features = nn.Sequential(\n            # Conv Block 1: 3 -> 32 channels\n            nn.Conv2d(3, 32, kernel_size=3, padding=1),\n            nn.BatchNorm2d(32),\n            nn.ReLU(),\n            nn.MaxPool2d(2, 2),     # 32x32 -> 16x16\n\n            # Conv Block 2: 32 -> 64 channels\n            nn.Conv2d(32, 64, kernel_size=3, padding=1),\n            nn.BatchNorm2d(64),\n            nn.ReLU(),\n            nn.MaxPool2d(2, 2),     # 16x16 -> 8x8\n\n            # Conv Block 3: 64 -> 128 channels\n            nn.Conv2d(64, 128, kernel_size=3, padding=1),\n            nn.BatchNorm2d(128),\n            nn.ReLU(),\n            nn.AdaptiveAvgPool2d(1)  # Global Average Pooling\n        )\n        self.classifier = nn.Sequential(\n            nn.Linear(128, 256),\n            nn.ReLU(),\n            nn.Dropout(0.5),\n            nn.Linear(256, num_classes)\n        )\n\n    def forward(self, x):\n        x = self.features(x)\n        x = x.view(x.size(0), -1)  # Flatten\n        x = self.classifier(x)\n        return x\n\n# Keras equivalent\n# from tensorflow import keras\n# model = keras.Sequential([\n#     keras.layers.Conv2D(32, 3, activation='relu', padding='same'),\n#     keras.layers.MaxPooling2D(),\n#     keras.layers.Conv2D(64, 3, activation='relu', padding='same'),\n#     keras.layers.MaxPooling2D(),\n#     keras.layers.GlobalAveragePooling2D(),\n#     keras.layers.Dense(256, activation='relu'),\n#     keras.layers.Dropout(0.5),\n#     keras.layers.Dense(10, activation='softmax')\n# ])`
  },
  {
    id: 'rnn-lstm-gru',
    icon: '🔁',
    title: 'RNN, LSTM & GRU',
    color: '#10b981',
    theory: `<b>RNNs</b> process sequential data by maintaining a hidden state. <b>LSTMs</b> add forget/input/output gates to control information flow, solving the vanishing gradient. <b>GRUs</b> simplify LSTMs with only reset and update gates.`,
    points: [
      '<b>Vanilla RNN</b>: hₜ = tanh(Wₕh hₜ₋₁ + Wₓₕ xₜ + b). Suffers from vanishing gradient → can\'t learn long dependencies.',
      '<b>LSTM</b>: 3 gates (forget, input, output) + cell state. Cell state acts as "highway" for gradients.',
      '<b>Forget Gate</b>: fₜ = σ(Wₑ[hₜ₋₁, xₜ]) — decides what to discard from cell state',
      '<b>Input Gate</b>: iₜ = σ(Wᵢ[hₜ₋₁, xₜ]) — decides what new info to store',
      '<b>Output Gate</b>: oₜ = σ(Wₒ[hₜ₋₁, xₜ]) — decides what to output',
      '<b>GRU</b>: 2 gates (reset, update). Simpler, faster, often comparable to LSTM.',
      '<b>Bidirectional</b>: Two RNNs (forward + backward) → captures both past and future context',
      '<b>When to use</b>: Time series, NLP (before Transformers), speech, music. Now largely replaced by Transformers for NLP.',
      '<b>Teacher Forcing</b>: Feed ground truth as next input during training (speeds convergence)'
    ],
    code: `import torch\nimport torch.nn as nn\n\n# LSTM for Sequence Classification\nclass LSTMClassifier(nn.Module):\n    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim,\n                 n_layers=2, bidirectional=True, dropout=0.3):\n        super().__init__()\n        self.embedding = nn.Embedding(vocab_size, embed_dim)\n        self.lstm = nn.LSTM(\n            embed_dim, hidden_dim,\n            num_layers=n_layers,\n            bidirectional=bidirectional,\n            dropout=dropout,\n            batch_first=True\n        )\n        self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim,\n                           output_dim)\n        self.dropout = nn.Dropout(dropout)\n\n    def forward(self, text):\n        embedded = self.dropout(self.embedding(text))\n        output, (hidden, cell) = self.lstm(embedded)\n        # Concat last hidden states from both directions\n        if self.lstm.bidirectional:\n            hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)\n        else:\n            hidden = hidden[-1]\n        return self.fc(self.dropout(hidden))\n\n# GRU (simpler alternative)\ngru = nn.GRU(input_size=100, hidden_size=256,\n             num_layers=2, batch_first=True, bidirectional=True)\n\n# Keras\n# model = keras.Sequential([\n#     keras.layers.Embedding(vocab_size, 128),\n#     keras.layers.Bidirectional(keras.layers.LSTM(128, return_sequences=True)),\n#     keras.layers.Bidirectional(keras.layers.LSTM(64)),\n#     keras.layers.Dense(64, activation='relu'),\n#     keras.layers.Dense(1, activation='sigmoid')\n# ])`
  },
  {
    id: 'transformers',
    icon: '🤖',
    title: 'Transformers & Self-Attention',
    color: '#ec4899',
    theory: `The Transformer architecture ("Attention Is All You Need", 2017) replaced RNNs for NLP. It uses <b>Self-Attention</b> to capture relationships between all positions in a sequence simultaneously (no recurrence), enabling massive parallelization.`,
    points: [
      '<b>Self-Attention</b>: For each token, compute weighted sum of all other tokens. Weights = how relevant each token is.',
      '<b>Q, K, V</b>: Query, Key, Value matrices. Attention(Q,K,V) = softmax(QKᵀ/√d_k)V',
      '<b>Multi-Head Attention</b>: Run attention multiple times in parallel with different projections → captures different relationship types',
      '<b>Positional Encoding</b>: Since no recurrence, add position info via sinusoidal or learned embeddings',
      '<b>Encoder-Decoder</b>: Encoder processes input, Decoder generates output with cross-attention',
      '<b>BERT</b>: Encoder-only, bidirectional, pre-trained with MLM + NSP. Great for classification, NER, QA.',
      '<b>GPT</b>: Decoder-only, autoregressive (left-to-right). Great for text generation.',
      '<b>T5</b>: Encoder-Decoder, treats all tasks as text-to-text.',
      '<b>Vision Transformer (ViT)</b>: Applies transformer to image patches — competitive with CNNs',
      'Key insight: O(n²) attention allows every token to "see" every other token directly (vs RNN\'s sequential O(n))'
    ],
    code: `import torch\nimport torch.nn as nn\nimport math\n\n# Self-Attention from scratch\nclass SelfAttention(nn.Module):\n    def __init__(self, embed_dim, num_heads):\n        super().__init__()\n        self.num_heads = num_heads\n        self.head_dim = embed_dim // num_heads\n        self.W_q = nn.Linear(embed_dim, embed_dim)\n        self.W_k = nn.Linear(embed_dim, embed_dim)\n        self.W_v = nn.Linear(embed_dim, embed_dim)\n        self.W_o = nn.Linear(embed_dim, embed_dim)\n\n    def forward(self, x):\n        B, T, C = x.shape\n        # Project to Q, K, V\n        Q = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)\n        K = self.W_k(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)\n        V = self.W_v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)\n\n        # Scaled Dot-Product Attention\n        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)\n        attn = torch.softmax(scores, dim=-1)\n        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, C)\n        return self.W_o(out)\n\n# Using Hugging Face Transformers\n# from transformers import BertModel, BertTokenizer\n# tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')\n# model = BertModel.from_pretrained('bert-base-uncased')\n# inputs = tokenizer("Hello world", return_tensors="pt")\n# outputs = model(**inputs)\n# embeddings = outputs.last_hidden_state\n\n# PyTorch built-in\nencoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=8, batch_first=True)\ntransformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)`
  },
  {
    id: 'gan',
    icon: '🎨',
    title: 'Generative Adversarial Networks (GANs)',
    color: '#f59e0b',
    theory: `GANs consist of two networks in a minimax game: a <b>Generator</b> creates fake data, and a <b>Discriminator</b> distinguishes real from fake. Training alternates between them until the generator produces realistic data.`,
    points: [
      '<b>Generator G</b>: Maps random noise z ~ N(0,1) to realistic data. Tries to fool the discriminator.',
      '<b>Discriminator D</b>: Binary classifier — outputs probability that input is real vs fake.',
      '<b>Minimax Game</b>: min_G max_D [ E[log D(x)] + E[log(1 - D(G(z)))] ]',
      '<b>Mode Collapse</b>: Generator produces limited variety → fix with minibatch discrimination, Wasserstein loss',
      '<b>Training Instability</b>: Hard to train; discriminator often overpowers generator',
      '<b>DCGAN</b>: Uses convolutions instead of fully connected layers → more stable',
      '<b>WGAN</b>: Wasserstein distance loss → smoother gradients, more stable training',
      '<b>Conditional GAN (cGAN)</b>: Both G and D receive class label as input → controlled generation',
      '<b>StyleGAN</b>: State-of-art face generation with style mixing',
      '<b>Applications</b>: Image generation, super-resolution, style transfer, data augmentation, deepfakes'
    ],
    code: `import torch\nimport torch.nn as nn\n\n# Simple GAN\nclass Generator(nn.Module):\n    def __init__(self, latent_dim=100, img_dim=784):\n        super().__init__()\n        self.net = nn.Sequential(\n            nn.Linear(latent_dim, 256),\n            nn.LeakyReLU(0.2),\n            nn.Linear(256, 512),\n            nn.LeakyReLU(0.2),\n            nn.Linear(512, img_dim),\n            nn.Tanh()  # Output in [-1, 1]\n        )\n    def forward(self, z):\n        return self.net(z)\n\nclass Discriminator(nn.Module):\n    def __init__(self, img_dim=784):\n        super().__init__()\n        self.net = nn.Sequential(\n            nn.Linear(img_dim, 512),\n            nn.LeakyReLU(0.2),\n            nn.Linear(512, 256),\n            nn.LeakyReLU(0.2),\n            nn.Linear(256, 1),\n            nn.Sigmoid()\n        )\n    def forward(self, x):\n        return self.net(x)\n\n# Training Loop (simplified)\n# for real_imgs in dataloader:\n#     # Train Discriminator\n#     z = torch.randn(batch_size, latent_dim)\n#     fake_imgs = generator(z)\n#     d_loss = -torch.mean(torch.log(discriminator(real_imgs))\n#                        + torch.log(1 - discriminator(fake_imgs.detach())))\n#     d_loss.backward(); d_optimizer.step()\n#\n#     # Train Generator\n#     z = torch.randn(batch_size, latent_dim)\n#     fake_imgs = generator(z)\n#     g_loss = -torch.mean(torch.log(discriminator(fake_imgs)))\n#     g_loss.backward(); g_optimizer.step()`
  },
  {
    id: 'autoencoder',
    icon: '🔄',
    title: 'Autoencoders & VAE',
    color: '#06b6d4',
    theory: `An <b>Autoencoder</b> learns to compress data into a low-dimensional latent space (encoder) and reconstruct it (decoder). A <b>Variational Autoencoder (VAE)</b> adds probabilistic constraints to the latent space, enabling generation of new data.`,
    points: [
      '<b>Encoder</b>: Maps input x to latent representation z (bottleneck)',
      '<b>Decoder</b>: Reconstructs x\' from z. Loss = reconstruction error (MSE or BCE)',
      '<b>Bottleneck</b>: Forces the network to learn a compressed representation',
      '<b>Denoising AE</b>: Add noise to input, train to reconstruct clean version → more robust features',
      '<b>Sparse AE</b>: Add sparsity constraint on latent layer → learn more meaningful features',
      '<b>VAE</b>: Encoder outputs μ and σ (not fixed z). Latent space is continuous → can sample to generate new data.',
      '<b>VAE Loss</b>: Reconstruction Loss + KL Divergence (regularizes latent space to be Gaussian)',
      '<b>Reparameterization Trick</b>: z = μ + σ ⋅ ε, where ε ~ N(0,1) — makes sampling differentiable',
      '<b>Uses</b>: Dimensionality reduction, anomaly detection, denoising, generative models'
    ],
    code: `import torch\nimport torch.nn as nn\n\n# Autoencoder\nclass Autoencoder(nn.Module):\n    def __init__(self, input_dim=784, latent_dim=32):\n        super().__init__()\n        self.encoder = nn.Sequential(\n            nn.Linear(input_dim, 256),\n            nn.ReLU(),\n            nn.Linear(256, latent_dim)\n        )\n        self.decoder = nn.Sequential(\n            nn.Linear(latent_dim, 256),\n            nn.ReLU(),\n            nn.Linear(256, input_dim),\n            nn.Sigmoid()\n        )\n    def forward(self, x):\n        z = self.encoder(x)\n        return self.decoder(z)\n\n# Variational Autoencoder (VAE)\nclass VAE(nn.Module):\n    def __init__(self, input_dim=784, latent_dim=32):\n        super().__init__()\n        self.encoder = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU())\n        self.fc_mu = nn.Linear(256, latent_dim)\n        self.fc_logvar = nn.Linear(256, latent_dim)\n        self.decoder = nn.Sequential(\n            nn.Linear(latent_dim, 256), nn.ReLU(),\n            nn.Linear(256, input_dim), nn.Sigmoid()\n        )\n\n    def reparameterize(self, mu, logvar):\n        std = torch.exp(0.5 * logvar)\n        eps = torch.randn_like(std)\n        return mu + eps * std\n\n    def forward(self, x):\n        h = self.encoder(x)\n        mu, logvar = self.fc_mu(h), self.fc_logvar(h)\n        z = self.reparameterize(mu, logvar)\n        return self.decoder(z), mu, logvar\n\n# VAE Loss = Reconstruction + KL Divergence\n# recon_loss = F.binary_cross_entropy(x_recon, x, reduction='sum')\n# kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())`
  },
  {
    id: 'transfer-learning',
    icon: '🚀',
    title: 'Transfer Learning & Fine-Tuning',
    color: '#10b981',
    theory: `Transfer Learning uses a model pretrained on a large dataset (ImageNet, Wikipedia) as a starting point for a new task. <b>Feature Extraction</b> freezes pretrained layers, only training the new head. <b>Fine-Tuning</b> unfreezes some/all layers and trains with a small learning rate.`,
    points: [
      '<b>Feature Extraction</b>: Freeze all pretrained layers, replace & train only the classification head',
      '<b>Fine-Tuning</b>: Unfreeze top layers (or all) + train with very small LR (1e-5 to 1e-4)',
      '<b>Strategy</b>: Start with feature extraction → if accuracy plateaus, fine-tune top layers → then gradually unfreeze more',
      '<b>Common Pretrained Models</b>: ResNet, EfficientNet, VGG (vision); BERT, GPT, RoBERTa (NLP)',
      '<b>Domain Adaptation</b>: Source and target domains differ → fine-tune with small LR + more epochs',
      '<b>Learning Rate</b>: Use discriminative LR — lower LR for early layers, higher for later layers',
      '<b>Data Augmentation</b>: Especially important when target dataset is small',
      'When target data is small + similar to source → Feature Extraction works well',
      'When target data is large + different from source → Fine-Tune all layers'
    ],
    code: `import torch\nimport torchvision.models as models\nimport torch.nn as nn\n\n# --- PyTorch Transfer Learning ---\n# Load pretrained ResNet\nresnet = models.resnet50(weights='IMAGENET1K_V2')\n\n# Option 1: Feature Extraction (freeze all layers)\nfor param in resnet.parameters():\n    param.requires_grad = False\n\n# Replace final classification head\nresnet.fc = nn.Sequential(\n    nn.Linear(2048, 256),\n    nn.ReLU(),\n    nn.Dropout(0.3),\n    nn.Linear(256, num_classes)\n)\n\n# Option 2: Fine-Tuning (unfreeze last layers)\nfor param in resnet.layer4.parameters():\n    param.requires_grad = True\nfor param in resnet.fc.parameters():\n    param.requires_grad = True\n\n# Use different LR for pretrained vs new layers\noptimizer = torch.optim.Adam([\n    {'params': resnet.layer4.parameters(), 'lr': 1e-5},\n    {'params': resnet.fc.parameters(), 'lr': 1e-3}\n])\n\n# --- Keras equivalent ---\n# base = keras.applications.ResNet50(weights='imagenet', include_top=False)\n# base.trainable = False  # Freeze\n# model = keras.Sequential([\n#     base,\n#     keras.layers.GlobalAveragePooling2D(),\n#     keras.layers.Dense(256, activation='relu'),\n#     keras.layers.Dense(num_classes, activation='softmax')\n# ])\n\n# --- HuggingFace for NLP ---\n# from transformers import BertForSequenceClassification\n# model = BertForSequenceClassification.from_pretrained(\n#     'bert-base-uncased', num_labels=2\n# )`
  },
  {
    id: 'loss-functions',
    icon: '📉',
    title: 'Loss Functions for Deep Learning',
    color: '#ef4444',
    theory: `Loss functions measure the difference between predictions and ground truth. The choice of loss function depends on the task type (classification, regression, generation) and data characteristics (imbalance, label smoothing needs).`,
    points: [
      '<b>Cross-Entropy (CE)</b>: Standard for multi-class classification. L = -Σ y_i log(ŷ_i)',
      '<b>Binary Cross-Entropy (BCE)</b>: For binary/multi-label classification. L = -[y log(ŷ) + (1-y) log(1-ŷ)]',
      '<b>MSE</b>: Mean Squared Error for regression. Penalizes large errors heavily.',
      '<b>MAE / L1 Loss</b>: More robust to outliers than MSE. Gradient is constant.',
      '<b>Huber Loss</b>: MSE for small errors, MAE for large errors. Smooth transition at δ.',
      '<b>Focal Loss</b>: Down-weights easy examples, focuses on hard ones. Great for class imbalance. FL = -α(1-p)ᵞ log(p)',
      '<b>Hinge Loss</b>: Used in SVM. L = max(0, 1 - y·ŷ). Margin-based.',
      '<b>KL Divergence</b>: Measures difference between two distributions. Used in VAE.',
      '<b>Contrastive Loss</b>: For siamese networks. Brings similar pairs closer, pushes dissimilar apart.',
      '<b>Triplet Loss</b>: anchor, positive, negative. L = max(d(a,p) - d(a,n) + margin, 0)',
      '<b>Label Smoothing</b>: Replace hard 0/1 with soft labels (e.g., 0.1, 0.9) → prevents overconfidence'
    ],
    code: `import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n# Classification Losses\nce_loss = nn.CrossEntropyLoss()       # Multi-class (includes softmax)\nbce_loss = nn.BCEWithLogitsLoss()     # Binary (includes sigmoid)\n\n# With class weights (imbalanced data)\nweights = torch.tensor([1.0, 10.0])   # Weight minority class higher\nce_weighted = nn.CrossEntropyLoss(weight=weights)\n\n# Regression Losses\nmse_loss = nn.MSELoss()\nmae_loss = nn.L1Loss()\nhuber_loss = nn.SmoothL1Loss()\n\n# Focal Loss (for extreme imbalance)\nclass FocalLoss(nn.Module):\n    def __init__(self, alpha=0.25, gamma=2.0):\n        super().__init__()\n        self.alpha = alpha\n        self.gamma = gamma\n    def forward(self, logits, targets):\n        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')\n        pt = torch.exp(-bce)\n        return (self.alpha * (1 - pt) ** self.gamma * bce).mean()\n\n# Label Smoothing\nce_smooth = nn.CrossEntropyLoss(label_smoothing=0.1)\n\n# Triplet Loss\ntriplet_loss = nn.TripletMarginLoss(margin=1.0)\n# loss = triplet_loss(anchor, positive, negative)`
  },
  {
    id: 'weight-init',
    icon: '⚖️',
    title: 'Weight Initialization',
    color: '#8b5cf6',
    theory: `Proper weight initialization is crucial for training deep networks. Bad initialization causes vanishing/exploding gradients from the very first forward pass. Different activation functions require different initialization strategies.`,
    points: [
      '<b>Zero Init</b>: NEVER do this (except biases). All neurons compute same thing → symmetry problem.',
      '<b>Random Normal</b>: Too large variance → exploding gradients. Too small → vanishing.',
      '<b>Xavier/Glorot</b>: W ~ N(0, 2/(n_in + n_out)). Best for Sigmoid, Tanh. Keeps variance stable.',
      '<b>He/Kaiming</b>: W ~ N(0, 2/n_in). Designed for ReLU. Accounts for ReLU zeroing negative half.',
      '<b>Orthogonal</b>: Initialize with orthogonal matrix. Good for RNNs.',
      '<b>Pretrained</b>: Best initialization = use weights from a pretrained model (transfer learning)',
      'PyTorch defaults are usually reasonable (Kaiming uniform for Conv/Linear)',
      'Rule of thumb: <b>ReLU → He init</b>, <b>Sigmoid/Tanh → Xavier init</b>'
    ],
    code: `import torch.nn as nn\n\n# Xavier (Glorot) - for Sigmoid/Tanh\nnn.init.xavier_uniform_(layer.weight)\nnn.init.xavier_normal_(layer.weight)\n\n# He (Kaiming) - for ReLU\nnn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')\nnn.init.kaiming_normal_(layer.weight, nonlinearity='relu')\n\n# Initialize entire model\ndef init_weights(model):\n    for m in model.modules():\n        if isinstance(m, nn.Conv2d):\n            nn.init.kaiming_normal_(m.weight, mode='fan_out')\n            if m.bias is not None:\n                nn.init.zeros_(m.bias)\n        elif isinstance(m, nn.Linear):\n            nn.init.xavier_normal_(m.weight)\n            nn.init.zeros_(m.bias)\n        elif isinstance(m, nn.BatchNorm2d):\n            nn.init.ones_(m.weight)\n            nn.init.zeros_(m.bias)\n\nmodel.apply(init_weights)`
  },
  {
    id: 'normalization',
    icon: '📊',
    title: 'Batch Norm, Layer Norm & Dropout',
    color: '#3b82f6',
    theory: `<b>Batch Normalization</b> normalizes activations across the batch dimension, stabilizing training. <b>Layer Normalization</b> normalizes across features (used in Transformers). <b>Dropout</b> randomly zeros neurons during training for regularization.`,
    points: [
      '<b>Batch Norm</b>: Normalize over the batch → x\' = (x - μ_batch) / σ_batch, then scale/shift: y = γx\' + β',
      '<b>Benefits of BN</b>: Faster training, less sensitive to initialization, acts as regularizer',
      '<b>BN Placement</b>: Conv/Linear → BatchNorm → Activation (debate: some put BN after activation)',
      '<b>Layer Norm</b>: Normalize across features (per sample). Used in Transformers because batch-independent.',
      '<b>Instance Norm</b>: Normalize per sample per channel. Used in style transfer.',
      '<b>Group Norm</b>: Divide channels into groups, normalize per group. Works with small batches.',
      '<b>Dropout</b>: During training, randomly set p fraction of neurons to 0. During inference, use all neurons (scaled).',
      '<b>Dropout Rate</b>: Typically 0.1–0.5. Higher = stronger regularization. Don\'t use with Batch Norm (controversial).',
      '<b>Spatial Dropout</b>: Drop entire feature maps in CNNs (instead of individual neurons)'
    ],
    code: `import torch.nn as nn\n\n# Batch Normalization\nbn_1d = nn.BatchNorm1d(num_features=256)  # After Linear\nbn_2d = nn.BatchNorm2d(num_features=64)   # After Conv2d\n\n# Layer Normalization (used in Transformers)\nln = nn.LayerNorm(normalized_shape=512)\n\n# Instance Normalization (style transfer)\nin_norm = nn.InstanceNorm2d(64)\n\n# Group Normalization (small batch sizes)\ngn = nn.GroupNorm(num_groups=8, num_channels=64)\n\n# Dropout\ndropout = nn.Dropout(p=0.5)      # Standard\ndropout_2d = nn.Dropout2d(p=0.3) # Spatial dropout for CNNs\n\n# Usage in model\nclass Block(nn.Module):\n    def __init__(self, in_ch, out_ch):\n        super().__init__()\n        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)\n        self.bn = nn.BatchNorm2d(out_ch)\n        self.relu = nn.ReLU()\n        self.dropout = nn.Dropout2d(0.2)\n\n    def forward(self, x):\n        x = self.conv(x)\n        x = self.bn(x)      # After conv\n        x = self.relu(x)     # After BN\n        x = self.dropout(x)  # After activation\n        return x\n\n# Important: model.train() vs model.eval()\n# BN and Dropout behave differently during training vs inference!`
  },
  {
    id: 'embeddings',
    icon: '📝',
    title: 'Word Embeddings & Representation Learning',
    color: '#f59e0b',
    theory: `Word embeddings map discrete words to dense, continuous vectors where semantic similarity is captured by vector proximity. They are the foundation of modern NLP, transforming sparse one-hot vectors into meaningful representations.`,
    points: [
      '<b>One-Hot Encoding</b>: Sparse, high-dimensional, no semantic info. "cat" and "dog" are equally distant from "car".',
      '<b>Word2Vec</b>: Two architectures: CBOW (predict center from context) and Skip-Gram (predict context from center)',
      '<b>GloVe</b>: Global Vectors. Combines count-based (co-occurrence matrix) + prediction-based methods.',
      '<b>FastText</b>: Extends Word2Vec with subword (character n-gram) embeddings → handles OOV words.',
      '<b>Contextual Embeddings</b>: BERT, ELMo, GPT produce different embeddings for same word based on context.',
      '<b>Embedding Layer</b>: Learnable lookup table. nn.Embedding(vocab_size, embed_dim) in PyTorch.',
      '<b>Pretrained Embeddings</b>: word2vec-google-news, glove.6B, fasttext-wiki.',
      '<b>King - Man + Woman ≈ Queen</b>: Famous example of semantic arithmetic with word vectors.',
      '<b>Embedding Dim</b>: Typically 100–300 for classic embeddings, 768–1024 for BERT-style models.'
    ],
    code: `import torch\nimport torch.nn as nn\n\n# PyTorch Embedding Layer\nembedding = nn.Embedding(\n    num_embeddings=10000,  # Vocabulary size\n    embedding_dim=128      # Vector dimension\n)\ninput_ids = torch.tensor([1, 5, 23, 7])\nvectors = embedding(input_ids)  # Shape: [4, 128]\n\n# Using pretrained GloVe\n# import torchtext\n# glove = torchtext.vocab.GloVe(name='6B', dim=100)\n# vec = glove['king'] - glove['man'] + glove['woman']\n# # vec is close to glove['queen']\n\n# Initialize Embedding with pretrained weights\n# embedding.weight.data.copy_(pretrained_vectors)\n# embedding.weight.requires_grad = False  # Freeze (optional)\n\n# Using HuggingFace tokenizer + embeddings\n# from transformers import AutoTokenizer, AutoModel\n# tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')\n# model = AutoModel.from_pretrained('bert-base-uncased')\n# tokens = tokenizer("Hello world", return_tensors='pt')\n# output = model(**tokens)\n# contextual_embeddings = output.last_hidden_state  # Different per context!`
  },
  {
    id: 'lr-scheduling',
    icon: '⏱️',
    title: 'Learning Rate Scheduling & Training Tricks',
    color: '#06b6d4',
    theory: `<b>Learning Rate Scheduling</b> adjusts the LR during training for better convergence. Starting with a higher LR and gradually reducing it helps escape local minima early and converge to sharper optima later.`,
    points: [
      '<b>Step Decay</b>: Multiply LR by factor (e.g., 0.1) every N epochs. Simple and effective.',
      '<b>Cosine Annealing</b>: LR follows cosine curve from max to min. Smooth and widely used.',
      '<b>ReduceOnPlateau</b>: Reduce LR when validation loss stops improving. Adaptive.',
      '<b>Warm-up</b>: Start with very small LR, linearly increase to target LR → stabilizes early training.',
      '<b>One Cycle Policy</b>: Increase LR to max, then decrease. Super convergence → train faster.',
      '<b>Gradient Accumulation</b>: Simulate larger batch by accumulating gradients over multiple mini-batches.',
      '<b>Mixed Precision (FP16)</b>: Use half-precision floats → 2x memory savings, faster computation.',
      '<b>Early Stopping</b>: Monitor val loss, stop when no improvement for patience epochs.',
      '<b>Model EMA</b>: Exponential Moving Average of model weights → smoother, better generalization.'
    ],
    code: `import torch.optim as optim\nfrom torch.optim.lr_scheduler import (\n    StepLR, CosineAnnealingLR, ReduceLROnPlateau,\n    OneCycleLR, CosineAnnealingWarmRestarts\n)\n\noptimizer = optim.Adam(model.parameters(), lr=0.001)\n\n# Step Decay: LR * 0.1 every 30 epochs\nscheduler = StepLR(optimizer, step_size=30, gamma=0.1)\n\n# Cosine Annealing\nscheduler = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)\n\n# Reduce on Plateau\nscheduler = ReduceLROnPlateau(optimizer, mode='min',\n    factor=0.1, patience=10)\n\n# One Cycle (super convergence)\nscheduler = OneCycleLR(optimizer, max_lr=0.01,\n    steps_per_epoch=len(train_loader), epochs=30)\n\n# Training loop with scheduler\nfor epoch in range(num_epochs):\n    for batch in train_loader:\n        loss = train_step(batch)\n        loss.backward()\n        optimizer.step()\n        optimizer.zero_grad()\n        scheduler.step()  # Per step for OneCycle\n    # scheduler.step()  # Per epoch for Step/Cosine\n    # scheduler.step(val_loss)  # For ReduceOnPlateau\n\n# Mixed Precision Training\n# scaler = torch.cuda.amp.GradScaler()\n# with torch.cuda.amp.autocast():\n#     output = model(input)\n#     loss = criterion(output, target)\n# scaler.scale(loss).backward()\n# scaler.step(optimizer)\n# scaler.update()`
  },
  {
    id: 'object-detection',
    icon: '🔍',
    title: 'Object Detection & Segmentation',
    color: '#ec4899',
    theory: `Object detection combines <b>classification</b> (what?) with <b>localization</b> (where?) by predicting bounding boxes. <b>Segmentation</b> goes further by classifying each pixel. Two-stage detectors (R-CNN) are accurate; one-stage (YOLO, SSD) are fast.`,
    points: [
      '<b>R-CNN Family</b>: Region proposals → CNN features → classify. R-CNN → Fast R-CNN → Faster R-CNN.',
      '<b>YOLO</b>: You Only Look Once. Single-pass, divides image into grid, predicts boxes + classes simultaneously. Very fast.',
      '<b>SSD</b>: Single Shot Detector. Multi-scale feature maps for detection at different sizes.',
      '<b>Anchor Boxes</b>: Predefined box shapes at each grid cell. Model predicts offsets from anchors.',
      '<b>IoU (Intersection over Union)</b>: Measures overlap between predicted and ground truth boxes. IoU > 0.5 = "correct".',
      '<b>NMS (Non-Max Suppression)</b>: Remove duplicate detections by keeping highest confidence box.',
      '<b>Feature Pyramid Network (FPN)</b>: Multi-scale feature maps for detecting objects at different sizes.',
      '<b>Semantic Segmentation</b>: Classify every pixel (FCN, U-Net, DeepLab). U-Net is standard for medical imaging.',
      '<b>Instance Segmentation</b>: Detect + segment individual objects (Mask R-CNN).'
    ],
    code: `# Using pretrained models (PyTorch)\nimport torchvision\n\n# Faster R-CNN (pretrained on COCO)\nmodel = torchvision.models.detection.fasterrcnn_resnet50_fpn(\n    weights='DEFAULT'\n)\nmodel.eval()\n\n# Custom number of classes\nfrom torchvision.models.detection.faster_rcnn import FastRCNNPredictor\nnum_classes = 5  # your classes + background\nin_features = model.roi_heads.box_predictor.cls_score.in_features\nmodel.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)\n\n# YOLOv8 (Ultralytics)\n# from ultralytics import YOLO\n# model = YOLO('yolov8n.pt')  # nano, small, medium, large, xlarge\n# results = model.predict('image.jpg')\n# results = model.train(data='coco.yaml', epochs=100)\n\n# U-Net for Segmentation\n# import segmentation_models_pytorch as smp\n# model = smp.Unet(\n#     encoder_name='resnet34',\n#     encoder_weights='imagenet',\n#     in_channels=3,\n#     classes=1  # binary segmentation\n# )\n\n# IoU / mAP calculation\n# from torchmetrics.detection import MeanAveragePrecision\n# metric = MeanAveragePrecision()\n# metric.update(preds, targets)\n# print(metric.compute())`
  },
  {
    id: 'seq2seq',
    icon: '➡️',
    title: 'Sequence-to-Sequence & Attention',
    color: '#f59e0b',
    theory: `Seq2Seq models map an input sequence to an output sequence of potentially different length. The <b>Encoder</b> compresses the input into a context vector, and the <b>Decoder</b> generates the output token by token. <b>Attention</b> allows the decoder to focus on relevant parts of the input.`,
    points: [
      '<b>Encoder-Decoder</b>: Encoder (RNN/LSTM) → context vector → Decoder (RNN/LSTM) generates output',
      '<b>Bottleneck Problem</b>: Fixed-size context vector can\'t capture long sequences → Attention solves this',
      '<b>Bahdanau Attention</b>: Additive attention. Decoder attends to all encoder hidden states at each step.',
      '<b>Luong Attention</b>: Multiplicative (dot-product) attention. Simpler, often equally effective.',
      '<b>Teacher Forcing</b>: Feed ground truth token (not prediction) as next decoder input during training.',
      '<b>Beam Search</b>: At each step, keep top-k most likely sequences instead of greedy single token.',
      '<b>Applications</b>: Machine Translation, Text Summarization, Chatbots, Speech-to-Text.',
      'Transformers are now preferred over LSTM-based Seq2Seq for most NLP tasks.'
    ],
    code: `import torch\nimport torch.nn as nn\n\n# Seq2Seq with Attention\nclass Encoder(nn.Module):\n    def __init__(self, vocab_size, embed_dim, hidden_dim):\n        super().__init__()\n        self.embedding = nn.Embedding(vocab_size, embed_dim)\n        self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)\n\n    def forward(self, x):\n        embedded = self.embedding(x)\n        outputs, (hidden, cell) = self.rnn(embedded)\n        return outputs, hidden, cell  # outputs for attention\n\nclass Attention(nn.Module):\n    def __init__(self, hidden_dim):\n        super().__init__()\n        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)\n        self.v = nn.Linear(hidden_dim, 1, bias=False)\n\n    def forward(self, decoder_hidden, encoder_outputs):\n        # decoder_hidden: [batch, hidden]\n        # encoder_outputs: [batch, seq_len, hidden]\n        seq_len = encoder_outputs.shape[1]\n        hidden = decoder_hidden.unsqueeze(1).repeat(1, seq_len, 1)\n        energy = torch.tanh(self.attn(torch.cat([hidden, encoder_outputs], dim=2)))\n        attention = self.v(energy).squeeze(2)\n        return torch.softmax(attention, dim=1)\n\n# Beam Search (decoding)\n# At each step, keep top-K candidates:\n# beam = [(score, sequence)] for K beams\n# For each beam, try all vocab tokens, keep top K overall`
  },
  {
    id: 'dl-interview',
    icon: '🎯',
    title: 'Deep Learning Interview Q&A',
    color: '#ef4444',
    theory: `Common deep learning interview questions with concise, interview-ready answers. These cover fundamental concepts that interviewers frequently ask about.`,
    points: [
      '<b>Why ReLU over Sigmoid?</b> — No vanishing gradient on positive side, sparse activation, computationally cheap.',
      '<b>Why Batch Norm?</b> — Reduces internal covariate shift, allows higher LR, acts as regularizer.',
      '<b>Dropout at test time?</b> — Disabled. Weights are scaled by (1-p) to compensate, or train with inverted dropout.',
      '<b>How does LSTM solve vanishing gradient?</b> — Cell state acts as gradient highway; forget gate learns what to remember.',
      '<b>Transformer vs RNN?</b> — Transformer parallelizes (O(1) sequential steps vs O(n)), captures long-range deps, but O(n²) memory.',
      '<b>Why skip connections in ResNet?</b> — Gradient flows directly through identity mapping, enables 100+ layer training.',
      '<b>Epoch vs Batch vs Iteration?</b> — Epoch = full pass through data. Batch = subset per step. Iterations = n_samples / batch_size.',
      '<b>BatchNorm vs LayerNorm?</b> — BN normalizes across batch (same feature), LN normalizes across features (same sample). LN for Transformers, BN for CNNs.',
      '<b>Why learning rate warm-up?</b> — Large LR at start destabilizes randomly initialized weights. Warm-up gives gradients time to calibrate.',
      '<b>1x1 convolution purpose?</b> — Cross-channel interaction, dimensionality reduction (channel-wise), computational savings.',
      '<b>Global Average Pooling vs Flatten?</b> — GAP has no parameters, reduces overfitting, spatial invariance. Flatten → huge FC layer.',
      '<b>How many parameters in Conv layer?</b> — (kernel_h × kernel_w × in_channels + 1) × out_channels (the +1 is bias).'
    ],
    code: `# Parameter Counting\nimport torch.nn as nn\n\n# Conv2d params: (k*k*C_in + 1) * C_out\nconv = nn.Conv2d(3, 64, kernel_size=3)  # (3*3*3+1)*64 = 1,792\nprint(sum(p.numel() for p in conv.parameters()))  # 1792\n\n# Linear params: (in_features + 1) * out_features\nfc = nn.Linear(512, 10)  # (512+1)*10 = 5,130\nprint(sum(p.numel() for p in fc.parameters()))  # 5130\n\n# Total model parameters\ndef count_params(model):\n    total = sum(p.numel() for p in model.parameters())\n    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)\n    print(f"Total: {total:,} | Trainable: {trainable:,}")\n\n# Receptive Field (how much input each output pixel sees)\n# Layer 1: Conv 3x3 -> RF = 3\n# Layer 2: Conv 3x3 -> RF = 5\n# Layer 3: Conv 3x3 -> RF = 7\n# After MaxPool 2x2: RF doubles\n# RF grows linearly with depth (for stacked 3x3)\n# Two 3x3 convs = one 5x5 conv (less params, more nonlinearity)`
  }
];

// ─── Build Deep Learning ───
function buildDeepLearning() {
  const container = document.getElementById('dl-container');
  if (!container) return;

  dlTopics.forEach(topic => {
    const card = document.createElement('div');
    card.className = 'algo-card dl-card';
    card.dataset.name = topic.title.toLowerCase();

    card.innerHTML = `
      <div class="algo-card-header">
        <div class="left">
          <div class="algo-badge" style="background:linear-gradient(135deg, ${topic.color}, ${topic.color}dd); font-size:1.1rem;">${topic.icon}</div>
          <h3>${topic.title}</h3>
        </div>
        <span class="type-tag tag-deep">Deep Learning</span>
        <span class="expand-icon">▾</span>
      </div>
      <div class="algo-card-body">
        <div class="explanation">
          <h4>📖 Theory & Intuition</h4>
          <p>${topic.theory}</p>
        </div>

        <div class="explanation">
          <h4>🔑 Key Points & Interview Tips</h4>
          <ul>
            ${topic.points.map(p => `<li>${p}</li>`).join('')}
          </ul>
        </div>

        <div class="code-block" style="border:1px solid var(--border-color); border-radius:var(--radius-sm); margin-top:16px;">
          <button class="copy-btn" onclick="copyCode(this)" style="opacity:1;">Copy</button>
          <pre style="font-size:0.76rem;">${topic.code}</pre>
        </div>
      </div>
    `;

    card.querySelector('.algo-card-header').addEventListener('click', () => {
      card.classList.toggle('expanded');
    });

    container.appendChild(card);
  });
}
