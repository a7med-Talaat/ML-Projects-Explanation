window.ML_EXPLANATIONS = [
  {
    "id": "project1",
    "badge": "Project 1 · Regression",
    "title_en": "Predicting Diabetes Disease Progression",
    "title_ar": "توقع تطوّر مرض السكري بعد سنة واحدة",
    "subtitle_en": "Every single line of project1_regression.ipynb explained in simple English & Arabic — plus every number and hidden detail.",
    "subtitle_ar": "شرح كل سطر من ملف project1_regression.ipynb بالإنجليزية والعربية البسيطة مع توضيح كل رقم وكل سر تقني.",
    "problem_en": "We have 442 diabetes patients (Efron et al., 2004). Given age, sex, BMI, blood pressure, and 6 blood test values (s1–s6), we predict one continuous number: disease_progression (one year later, ~25 to 346, higher = worse).",
    "problem_ar": "لدينا بيانات 442 مريض سكري (دراسة إفرون 2004). باستخدام العمر، الجنس، مؤشر كتلة الجسم، ضغط الدم، و6 تحاليل دم (s1 إلى s6)، نتوقع رقماً مستمراً واحداً هو disease_progression (مدى تفاقم المرض بعد سنة، من ~25 إلى 346، وكلما زاد الرقم زادت الخطورة).",
    "pdf_name": "Project1_Regression_Explanation.pdf",
    "key_numbers": [
      [
        "442",
        "Total diabetes patients in the dataset (11 columns: 10 features + 1 target).",
        "إجمالي عدد مرضى السكري في البيانات (11 عموداً: 10 خصائص + هدف واحد)."
      ],
      [
        "test_size=0.2",
        "20% held out for final testing (89 patients), 80% for training (353 patients).",
        "حجز 20% للاختبار النهائي (89 مريضاً) و80% للتدريب (353 مريضاً)."
      ],
      [
        "random_state=42",
        "Fixes the random shuffle so every run gives the exact same split & results.",
        "تثبيت العشوائية حتى تعطي كل تجربة نفس التقسيم ونفس النتائج بالضبط."
      ],
      [
        "cv=5",
        "5-fold cross-validation: splits training data into 5 slices so each slice validates once.",
        "التحقق المتقاطع 5 مرات: يقسم بيانات التدريب إلى 5 أجزاء للاختبار العادل."
      ],
      [
        "n_jobs=-1",
        "Uses ALL available CPU cores in parallel to make GridSearchCV much faster.",
        "يستخدم كل أنوية المعالج بالتوازي لتسريع عملية البحث عن أفضل الإعدادات."
      ],
      [
        "n_repeats=10",
        "Shuffles each feature 10 times to measure permutation importance reliably.",
        "يخلط قيم كل عمود 10 مرات لقياس مدى أهميته بشكل موثوق ومستقر."
      ]
    ],
    "cells": [
      {
        "cell_index": 1,
        "title_en": "Cell 1 — Importing Libraries",
        "title_ar": "الخلية 1 — استيراد المكتبات",
        "raw_code": "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score\nfrom sklearn.compose import ColumnTransformer\nfrom sklearn.preprocessing import StandardScaler, OneHotEncoder\nfrom sklearn.pipeline import Pipeline\nfrom sklearn.dummy import DummyRegressor\nfrom sklearn.linear_model import LinearRegression\nfrom sklearn.neighbors import KNeighborsRegressor\nfrom sklearn.tree import DecisionTreeRegressor\nfrom sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor\nfrom sklearn.svm import SVR\nfrom sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score\nfrom sklearn.inspection import permutation_importance",
        "lines": [
          {
            "line_no": 1,
            "code": "import pandas as pd",
            "en": "Import pandas (aliased as pd) for working with tables/DataFrames and reading CSV files.",
            "ar": "استيراد مكتبة pandas (باسم مختصر pd) للتعامل مع الجداول وقراءة ملفات CSV.",
            "secret": "Standard alias `pd` is used everywhere in Python data science."
          },
          {
            "line_no": 2,
            "code": "import numpy as np",
            "en": "Import numpy (aliased as np) for fast math, arrays, square roots, and averages.",
            "ar": "استيراد مكتبة numpy (باسم مختصر np) للعمليات الرياضية السريعة والمصفوفات والجذر التربيعي.",
            "secret": "NumPy runs C-optimized math much faster than plain Python loops."
          },
          {
            "line_no": 3,
            "code": "import matplotlib.pyplot as plt",
            "en": "Import matplotlib.pyplot (as plt) as the base engine for creating charts and figures.",
            "ar": "استيراد matplotlib.pyplot (باسم plt) كالمحرك الأساسي لرسم المخططات البيانية.",
            "secret": "`plt` manages figure sizes, titles, axis labels, and `plt.show()`."
          },
          {
            "line_no": 4,
            "code": "import seaborn as sns",
            "en": "Import seaborn (as sns) for prettier, higher-level statistical plots (histograms, heatmaps).",
            "ar": "استيراد seaborn (باسم sns) لرسم مخططات إحصائية أجمل وأسهل مثل المدرج والخريطة الحرارية.",
            "secret": "Seaborn is built right on top of matplotlib."
          },
          {
            "line_no": 5,
            "code": "from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score",
            "en": "Import tools to split data (train_test_split), tune settings (GridSearchCV), and cross-validate (cross_val_score).",
            "ar": "استيراد أدوات تقسيم البيانات، وضبط أفضل الإعدادات (GridSearchCV)، والتحقق المتقاطع.",
            "secret": "These three tools protect us from overfitting and lucky splits."
          },
          {
            "line_no": 6,
            "code": "from sklearn.compose import ColumnTransformer",
            "en": "Import ColumnTransformer to apply different preprocessing steps to different columns at once.",
            "ar": "استيراد ColumnTransformer لتطبيق خطوات تجهيز مختلفة على أعمدة مختلفة في نفس الوقت.",
            "secret": "Lets numerical columns get scaled while categorical columns get one-hot encoded."
          },
          {
            "line_no": 7,
            "code": "from sklearn.preprocessing import StandardScaler, OneHotEncoder",
            "en": "Import StandardScaler (centers numbers around 0 with std=1) and OneHotEncoder (turns categories into 0/1 columns).",
            "ar": "استيراد StandardScaler لتوحيد مقياس الأرقام وOneHotEncoder لتحويل الفئات إلى أعمدة 0/1.",
            "secret": "Crucial for distance/margin models like KNN and SVR."
          },
          {
            "line_no": 8,
            "code": "from sklearn.pipeline import Pipeline",
            "en": "Import Pipeline to chain preprocessing + model together so NO data leaks from test into train.",
            "ar": "استيراد Pipeline لربط التجهيز والنموذج معاً في خطوة واحدة لمنع تسرب بيانات الاختبار.",
            "secret": "Big secret: scaling inside a Pipeline fits ONLY on training folds during CV!"
          },
          {
            "line_no": 9,
            "code": "from sklearn.dummy import DummyRegressor",
            "en": "Import DummyRegressor — a simple baseline model that just guesses the average every time.",
            "ar": "استيراد DummyRegressor وهو نموذج مرجعي بسيط يتوقع المتوسط دائماً.",
            "secret": "If your smart model can't beat DummyRegressor, something is wrong."
          },
          {
            "line_no": 10,
            "code": "from sklearn.linear_model import LinearRegression",
            "en": "Import LinearRegression (OLS) — fits the best straight line/plane through the features.",
            "ar": "استيراد LinearRegression لعمل خط/مستوى مستقيم يربط الخصائص بالهدف.",
            "secret": "Simple, fast, interpretable, and often surprisingly strong on small datasets like 442 rows."
          },
          {
            "line_no": 11,
            "code": "from sklearn.neighbors import KNeighborsRegressor",
            "en": "Import KNeighborsRegressor (KNN) — averages the target of the K closest training patients.",
            "ar": "استيراد KNeighborsRegressor (KNN) الذي يأخذ متوسط أقرب K مرضى للتوقع.",
            "secret": "Sensitive to feature scaling — that's why StandardScaler is essential."
          },
          {
            "line_no": 12,
            "code": "from sklearn.tree import DecisionTreeRegressor",
            "en": "Import DecisionTreeRegressor — learns a flowchart of if/else splits to predict numbers.",
            "ar": "استيراد DecisionTreeRegressor الذي يتعلم شجرة قرارات (إذا/وإلا) لتوقع الأرقام.",
            "secret": "Easy to overfit without limiting `max_depth` or `min_samples_leaf`."
          },
          {
            "line_no": 13,
            "code": "from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor",
            "en": "Import RandomForestRegressor (bagging many trees) and GradientBoostingRegressor (sequential error-fixing trees).",
            "ar": "استيراد الغابة العشوائية (أشجار كثيرة متوازية) والتعزيز المتدرج (أشجار متتابعة تصلح أخطاء سابقتها).",
            "secret": "Ensemble methods combine weak trees into much stronger predictors."
          },
          {
            "line_no": 14,
            "code": "from sklearn.svm import SVR",
            "en": "Import SVR (Support Vector Regressor) — fits a smooth curve inside an error tolerance tube.",
            "ar": "استيراد SVR الذي يرسم منحنى داخل هامش خطأ مسموح به.",
            "secret": "Usually wins on small scaled datasets — it actually wins Project 1!"
          },
          {
            "line_no": 15,
            "code": "from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score",
            "en": "Import regression metrics: MSE (squared error), MAE (absolute error), and R² (explained variance).",
            "ar": "استيراد مقاييس تقييم الانحدار: متوسط مربع الخطأ، متوسط الخطأ المطلق، ومعامل التحديد R².",
            "secret": "Taking `np.sqrt(mean_squared_error(...))` gives RMSE in the same units as the target."
          },
          {
            "line_no": 16,
            "code": "from sklearn.inspection import permutation_importance",
            "en": "Import permutation_importance to see which features matter most by shuffling each column.",
            "ar": "استيراد permutation_importance لمعرفة أهم الأعمدة عبر خلط قيم كل عمود وملاحظة هبوط الأداء.",
            "secret": "Works on ANY model (even SVR or black-box ensembles)."
          }
        ]
      },
      {
        "cell_index": 2,
        "title_en": "Cell 2 — Loading & Inspecting the Dataset",
        "title_ar": "الخلية 2 — تحميل البيانات وفحصها",
        "raw_code": "df = pd.read_csv('/content/diabetes_progression.csv')\nprint(f\"Dataset Shape: {df.shape} | Missing: {df.isnull().sum().sum()} | Duplicates: {df.duplicated().sum()}\")\ndisplay(df.head())",
        "lines": [
          {
            "line_no": 1,
            "code": "df = pd.read_csv('/content/diabetes_progression.csv')",
            "en": "Read the CSV dataset from Colab's `/content/` folder into a DataFrame called `df`.",
            "ar": "قراءة ملف CSV من مجلد Colab (`/content/`) ووضعه في جدول اسمه `df`.",
            "secret": "In our local Python script, we changed `/content/...` to the local `Project 1/data/` path."
          },
          {
            "line_no": 2,
            "code": "print(f\"Dataset Shape: {df.shape} | Missing: {df.isnull().sum().sum()} | Duplicates: {df.duplicated().sum()}\")",
            "en": "Print total rows & columns (`df.shape`), total missing values (double `.sum()` sums columns then overall), and duplicate rows.",
            "ar": "طباعة أبعاد البيانات (عدد الصفوف والأعمدة)، إجمالي القيم المفقودة، وعدد الصفوف المكررة.",
            "secret": "Result here: `(442, 11)`, Missing: `0`, Duplicates: `0` — very clean dataset!"
          },
          {
            "line_no": 3,
            "code": "display(df.head())",
            "en": "Show the first 5 rows nicely as a rich table in Jupyter/Colab (`display` is IPython-only).",
            "ar": "عرض أول 5 صفوف كجدول مرتب في Colab/Jupyter.",
            "secret": "`display()` only exists in notebooks — in plain `.py` scripts we use `print(df.head())`."
          }
        ]
      },
      {
        "cell_index": 4,
        "title_en": "Cell 4 — Visual Exploration (Target & Correlation)",
        "title_ar": "الخلية 4 — استكشاف بصري (الهدف والارتباط)",
        "raw_code": "fig, axes = plt.subplots(1, 2, figsize=(15, 5))\nsns.histplot(df['disease_progression'], kde=True, ax=axes[0], color='skyblue').set_title('Target Distribution')\nsns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1]).set_title('Correlation Matrix')\nplt.tight_layout()\nplt.show()",
        "lines": [
          {
            "line_no": 1,
            "code": "fig, axes = plt.subplots(1, 2, figsize=(15, 5))",
            "en": "Create a figure with 1 row and 2 side-by-side plots (`axes[0]` and `axes[1]`), size 15 inches wide by 5 inches tall.",
            "ar": "إنشاء شكل يحتوي على رسمين متجاورين (صف واحد وعمودان) بحجم 15×5 بوصة.",
            "secret": "`1, 2` = 1 row, 2 columns. `figsize=(15, 5)` prevents cramped labels."
          },
          {
            "line_no": 2,
            "code": "sns.histplot(df['disease_progression'], kde=True, ax=axes[0], color='skyblue').set_title('Target Distribution')",
            "en": "Plot a histogram + smooth KDE curve (`kde=True`) of the target column `disease_progression` in sky blue on the left chart.",
            "ar": "رسم توزيع الهدف `disease_progression` كمدرج تكراري مع منحنى ناعم باللون الأزرق السماوي على اليسار.",
            "secret": "`kde=True` draws the smooth Kernel Density Estimate line to reveal skewness or peaks."
          },
          {
            "line_no": 3,
            "code": "sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1]).set_title('Correlation Matrix')",
            "en": "Plot a color-coded correlation matrix (`df.corr()`) on the right chart with numbers shown (`annot=True`), 2 decimals (`fmt='.2f'`), red-blue colors (`coolwarm`).",
            "ar": "رسم مصفوفة الارتباط بالألوان على اليمين مع كتابة الأرقام منزلتين عشريتين وبألوان `coolwarm`.",
            "secret": "Correlation ranges from `-1` (opposite) to `+1` (moves together). `bmi` and `s5` correlate strongly with progression!"
          },
          {
            "line_no": 4,
            "code": "plt.tight_layout()",
            "en": "Automatically adjust spacing between the two charts so titles and labels don't overlap.",
            "ar": "تنظيم المسافات تلقائياً بين الرسمين حتى لا تتداخل العناوين والأرقام.",
            "secret": "Always good practice before `plt.show()`."
          },
          {
            "line_no": 5,
            "code": "plt.show()",
            "en": "Render and display the figure on screen.",
            "ar": "عرض الشكل النهائي على الشاشة.",
            "secret": "In headless app backends, we skip `plt.show()` or use `st.pyplot(fig)`."
          }
        ]
      },
      {
        "cell_index": 5,
        "title_en": "Cell 5 — Splitting Data & Building Preprocessing Pipeline",
        "title_ar": "الخلية 5 — تقسيم البيانات وبناء أنبوب التجهيز",
        "raw_code": "X = df.drop(columns=['disease_progression'])\ny = df['disease_progression']\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n\nnum_cols = X.select_dtypes(include=[np.number]).columns.tolist()\ncat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()\nif 'sex' in num_cols and len(X['sex'].unique()) <= 2:\n    num_cols.remove('sex')\n    cat_cols.append('sex')\n\npreprocessor = ColumnTransformer([\n    ('num', StandardScaler(), num_cols),\n    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)\n])\n\nprint(\"Numerical:\", num_cols, \"\\nCategorical:\", cat_cols)",
        "lines": [
          {
            "line_no": 1,
            "code": "X = df.drop(columns=['disease_progression'])",
            "en": "Create feature matrix `X` by dropping the answer column `disease_progression`.",
            "ar": "إنشاء مصفوفة الخصائص `X` بحذف عمود الهدف `disease_progression`.",
            "secret": "Axis/column drop ensures the model never sees the answer inside its inputs."
          },
          {
            "line_no": 2,
            "code": "y = df['disease_progression']",
            "en": "Create target vector `y` containing only the column we want to predict (`disease_progression`).",
            "ar": "إنشاء متغير الهدف `y` الذي يحتوي فقط على العمود الذي نريد توقعه.",
            "secret": "By convention: uppercase `X` = 2D table, lowercase `y` = 1D list of targets."
          },
          {
            "line_no": 3,
            "code": "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)",
            "en": "Split into training (80% = 353 rows) and testing (20% = 89 rows) sets using fixed seed `42`.",
            "ar": "تقسيم البيانات إلى 80% للتدريب (353 مريضاً) و20% للاختبار (89 مريضاً) ببذرة عشوائية 42.",
            "secret": "`test_size=0.2` holds out 20%. `random_state=42` makes results 100% reproducible."
          },
          {
            "line_no": 5,
            "code": "num_cols = X.select_dtypes(include=[np.number]).columns.tolist()",
            "en": "Automatically list all numeric column names (int/float) as `num_cols`.",
            "ar": "تجميع أسماء كل الأعمدة الرقمية تلقائياً في قائمة `num_cols`.",
            "secret": "`select_dtypes(include=[np.number])` finds numeric columns without hard-coding names."
          },
          {
            "line_no": 6,
            "code": "cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()",
            "en": "Automatically list all non-numeric column names (text/categories) as `cat_cols`.",
            "ar": "تجميع أسماء كل الأعمدة غير الرقمية تلقائياً في قائمة `cat_cols`.",
            "secret": "Here it starts empty `[]` because all raw columns are stored as numbers."
          },
          {
            "line_no": 7,
            "code": "if 'sex' in num_cols and len(X['sex'].unique()) <= 2:",
            "en": "Check if `'sex'` is inside `num_cols` AND has 2 or fewer unique values (it's binary: `1.0` and `2.0`).",
            "ar": "التحقق إن كان عمود `'sex'` رقمياً وله قيمتان فقط أو أقل (هنا `1.0` و`2.0`).",
            "secret": "Treating sex as a category avoids pretending `2` is 'twice as big' as `1`."
          },
          {
            "line_no": 8,
            "code": "    num_cols.remove('sex')",
            "en": "Remove `'sex'` from the numeric columns list.",
            "ar": "إزالة `'sex'` من قائمة الأعمدة الرقمية.",
            "secret": "So it won't be scaled by `StandardScaler`."
          },
          {
            "line_no": 9,
            "code": "    cat_cols.append('sex')",
            "en": "Add `'sex'` to the categorical columns list instead.",
            "ar": "إضافة `'sex'` إلى قائمة الأعمدة الفئوية بدلاً من ذلك.",
            "secret": "Now it will be cleanly one-hot encoded into two 0/1 columns."
          },
          {
            "line_no": 11,
            "code": "preprocessor = ColumnTransformer([",
            "en": "Start building a `ColumnTransformer` named `preprocessor` to process column groups in parallel.",
            "ar": "بدء بناء محول الأعمدة `preprocessor` لتجهيز كل نوع من الأعمدة بطريقة مناسبة.",
            "secret": "Transformers inside a Pipeline prevent data leakage during cross-validation."
          },
          {
            "line_no": 12,
            "code": "    ('num', StandardScaler(), num_cols),",
            "en": "Step `'num'`: standardize all `num_cols` to mean 0 and standard deviation 1 using `StandardScaler()`.",
            "ar": "الخطوة `'num'`: توحيد مقياس الأعمدة الرقمية بمتوسط 0 وانحراف معياري 1.",
            "secret": "Formula: `(x - mean) / std`. Calculated strictly from training data only!"
          },
          {
            "line_no": 13,
            "code": "    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)",
            "en": "Step `'cat'`: convert `cat_cols` into 0/1 columns; `handle_unknown='ignore'` avoids crashes if a new category appears.",
            "ar": "الخطوة `'cat'`: تحويل الأعمدة الفئوية إلى أعمدة 0/1 مع تجاهل أي فئة جديدة مستقبلاً بدون خطأ.",
            "secret": "`handle_unknown='ignore'` is a great production safety habit."
          },
          {
            "line_no": 14,
            "code": "])",
            "en": "Close the `ColumnTransformer` definition.",
            "ar": "إغلاق تعريف `ColumnTransformer`.",
            "secret": "Any column not listed would be dropped by default (`remainder='drop'`)."
          },
          {
            "line_no": 16,
            "code": "print(\"Numerical:\", num_cols, \"\\nCategorical:\", cat_cols)",
            "en": "Print the final detected numerical and categorical column lists to double-check our setup.",
            "ar": "طباعة القائمتين النهائيتين للأعمدة الرقمية والفئوية للتأكد من صحة الإعداد.",
            "secret": "Prints `Numerical: ['age','bmi','bp','s1'..'s6']` and `Categorical: ['sex']`."
          }
        ]
      },
      {
        "cell_index": 7,
        "title_en": "Cell 7 — Defining the 7 Regression Models",
        "title_ar": "الخلية 7 — تعريف نماذج الانحدار السبعة",
        "raw_code": "models = {\n    'Dummy Baseline': DummyRegressor(strategy='mean'),\n    'Linear Regression': LinearRegression(),\n    'KNN': KNeighborsRegressor(),\n    'Decision Tree': DecisionTreeRegressor(random_state=42),\n    'Random Forest': RandomForestRegressor(random_state=42),\n    'Gradient Boosting': GradientBoostingRegressor(random_state=42),\n    'SVR': SVR()\n}",
        "lines": [
          {
            "line_no": 1,
            "code": "models = {",
            "en": "Start a dictionary `models` mapping human-readable names to unfitted scikit-learn model objects.",
            "ar": "إنشاء قاموس `models` يربط اسم كل نموذج بالكائن البرمجي الخاص به قبل التدريب.",
            "secret": "Using a dictionary lets us loop through all 7 models cleanly with zero duplicated code."
          },
          {
            "line_no": 2,
            "code": "    'Dummy Baseline': DummyRegressor(strategy='mean'),",
            "en": "Baseline model: always predicts the training mean (`strategy='mean'`) — the 'floor' every real model must beat.",
            "ar": "النموذج المرجعي: يتوقع متوسط التدريب دائماً ليكون الحد الأدنى الذي يجب على النماذج الأخرى التفوق عليه.",
            "secret": "Produces R² ≈ 0 (actually `-0.012` on test here!)."
          },
          {
            "line_no": 3,
            "code": "    'Linear Regression': LinearRegression(),",
            "en": "Ordinary Least Squares Linear Regression — classic linear formula.",
            "ar": "الانحدار الخطي الكلاسيكي الذي يجد أفضل علاقة خطية.",
            "secret": "No major hyperparameters to tune, so it goes straight to `.fit()`."
          },
          {
            "line_no": 4,
            "code": "    'KNN': KNeighborsRegressor(),",
            "en": "K-Nearest Neighbors Regressor — averages the nearest neighbors' target values.",
            "ar": "نموذج أقرب الجيران الذي يتوقع بمتوسط أقرب المرضى شبهاً.",
            "secret": "Default `n_neighbors=5`, which we will tune in Cell 9."
          },
          {
            "line_no": 5,
            "code": "    'Decision Tree': DecisionTreeRegressor(random_state=42),",
            "en": "Decision Tree Regressor with `random_state=42` for reproducible tie-breaking.",
            "ar": "شجرة القرار مع تثبيت `random_state=42` لضمان تكرار نفس النتيجة.",
            "secret": "Trees can memorize training data if left unlimited."
          },
          {
            "line_no": 6,
            "code": "    'Random Forest': RandomForestRegressor(random_state=42),",
            "en": "Random Forest Regressor (ensemble of random trees) with fixed seed `42`.",
            "ar": "الغابة العشوائية (مجموعة أشجار قرار عشوائية) ببذرة عشوائية 42.",
            "secret": "Reduces overfitting compared to a single Decision Tree."
          },
          {
            "line_no": 7,
            "code": "    'Gradient Boosting': GradientBoostingRegressor(random_state=42),",
            "en": "Gradient Boosting Regressor (trees built sequentially to fix previous errors) with seed `42`.",
            "ar": "التعزيز المتدرج (أشجار متتالية تصلح أخطاء سابقتها) ببذرة 42.",
            "secret": "Usually very accurate on structured/tabular data."
          },
          {
            "line_no": 8,
            "code": "    'SVR': SVR()",
            "en": "Support Vector Regressor (RBF kernel by default) — finds a smooth nonlinear curve.",
            "ar": "نموذج SVR (بنواة RBF افتراضياً) لرسم منحنى غير خطي ناعم.",
            "secret": "Needs scaled features — which our Pipeline provides automatically!"
          },
          {
            "line_no": 9,
            "code": "}",
            "en": "Close the `models` dictionary.",
            "ar": "إغلاق قاموس النماذج `models`.",
            "secret": "Total: 1 baseline + 6 real ML algorithms."
          }
        ]
      },
      {
        "cell_index": 9,
        "title_en": "Cell 9 — Hyperparameter Tuning with GridSearchCV",
        "title_ar": "الخلية 9 — ضبط الإعدادات باستخدام GridSearchCV",
        "raw_code": "param_grids = {\n    'KNN': {'model__n_neighbors': [3, 5, 7, 10, 15]},\n    'Decision Tree': {'model__max_depth': [3, 5, 10, None], 'model__min_samples_leaf': [1, 2, 5]},\n    'Random Forest': {'model__n_estimators': [50, 100, 200], 'model__max_depth': [5, 10, None]},\n    'Gradient Boosting': {'model__learning_rate': [0.01, 0.05, 0.1], 'model__n_estimators': [50, 100, 200]},\n    'SVR': {'model__C': [0.1, 1, 10, 100], 'model__epsilon': [0.01, 0.1, 0.5]}\n}\n\ntuned_models = {}\nfor name, model in models.items():\n    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])\n    if name in param_grids:\n        grid = GridSearchCV(pipe, param_grids[name], cv=5, scoring='neg_mean_squared_error', n_jobs=-1).fit(X_train, y_train)\n        tuned_models[name] = grid.best_estimator_\n        print(f\"{name} Best Params: {grid.best_params_}\")\n    else:\n        tuned_models[name] = pipe.fit(X_train, y_train)",
        "lines": [
          {
            "line_no": 1,
            "code": "param_grids = {",
            "en": "Start `param_grids`: dictionary of hyperparameter combinations to test per model.",
            "ar": "بدء قاموس `param_grids` الذي يحتوي على القيم المقترحة لاختبارها لكل نموذج.",
            "secret": "Prefix `model__` (double underscore!) tells `Pipeline` which step owns that parameter."
          },
          {
            "line_no": 2,
            "code": "    'KNN': {'model__n_neighbors': [3, 5, 7, 10, 15]},",
            "en": "For KNN: test `5` neighbor counts: 3, 5, 7, 10, 15.",
            "ar": "لنموذج KNN: تجربة 5 قيم لعدد الجيران (3، 5، 7، 10، 15).",
            "secret": "Small K = noisy/flexible; larger K = smoother predictions. Winner here: `15`."
          },
          {
            "line_no": 3,
            "code": "    'Decision Tree': {'model__max_depth': [3, 5, 10, None], 'model__min_samples_leaf': [1, 2, 5]},",
            "en": "For Decision Tree: test 4 depths (`None` = unlimited) × 3 leaf sizes = `12` combos.",
            "ar": "لشجرة القرار: تجربة 4 أعماق (`None` يعني غير محدود) × 3 أحجام ورقية = 12 تركيبة.",
            "secret": "Bigger `min_samples_leaf` prevents tiny overfit leaves. Winner: depth `3`, leaf `5`."
          },
          {
            "line_no": 4,
            "code": "    'Random Forest': {'model__n_estimators': [50, 100, 200], 'model__max_depth': [5, 10, None]},",
            "en": "For Random Forest: test `50, 100, 200` trees × 3 depths = `9` combos.",
            "ar": "للغابة العشوائية: تجربة 50 أو 100 أو 200 شجرة × 3 أعماق = 9 تركيبات.",
            "secret": "Winner: `max_depth=5`, `n_estimators=200`."
          },
          {
            "line_no": 5,
            "code": "    'Gradient Boosting': {'model__learning_rate': [0.01, 0.05, 0.1], 'model__n_estimators': [50, 100, 200]},",
            "en": "For Gradient Boosting: test 3 learning rates (`0.01, 0.05, 0.1`) × 3 tree counts = `9` combos.",
            "ar": "للتعزيز المتدرج: تجربة 3 معدلات تعلّم × 3 أعداد أشجار = 9 تركيبات.",
            "secret": "Small learning rate takes careful steps. Winner: `lr=0.05`, `n_estimators=50`."
          },
          {
            "line_no": 6,
            "code": "    'SVR': {'model__C': [0.1, 1, 10, 100], 'model__epsilon': [0.01, 0.1, 0.5]}",
            "en": "For SVR: test penalty `C` (`0.1, 1, 10, 100`) × margin tube `epsilon` (`0.01, 0.1, 0.5`) = `12` combos.",
            "ar": "لنموذج SVR: تجربة معامل التنظيم `C` × هامش الخطأ `epsilon` = 12 تركيبة.",
            "secret": "Larger `C` penalizes errors harder. Winner: `C=10`, `epsilon=0.5`!"
          },
          {
            "line_no": 7,
            "code": "}",
            "en": "Close the `param_grids` dictionary.",
            "ar": "إغلاق قاموس `param_grids`.",
            "secret": "Total GridSearch fits: `(5+12+9+9+12) × 5 folds = 235` trainings!"
          },
          {
            "line_no": 9,
            "code": "tuned_models = {}",
            "en": "Create empty dictionary `tuned_models` to store each model's best fitted Pipeline.",
            "ar": "إنشاء قاموس فارغ `tuned_models` لحفظ أفضل نسخة مدربة من كل نموذج.",
            "secret": "Stores the entire Pipeline (scaler + model together)."
          },
          {
            "line_no": 10,
            "code": "for name, model in models.items():",
            "en": "Loop through every `(name, model)` pair in `models`.",
            "ar": "المرور على كل نموذج واسمه في قاموس `models`.",
            "secret": "Processes Dummy, Linear Regression, KNN, DT, RF, GB, and SVR in turn."
          },
          {
            "line_no": 11,
            "code": "    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])",
            "en": "Wrap `preprocessor` and `model` into a fresh scikit-learn `Pipeline`.",
            "ar": "ربط `preprocessor` و`model` داخل `Pipeline` جديد.",
            "secret": "Guarantees zero leakage because each CV fold fits its own scaler!"
          },
          {
            "line_no": 12,
            "code": "    if name in param_grids:",
            "en": "Check whether this model has hyperparameters to tune in `param_grids`.",
            "ar": "التحقق إن كان لهذا النموذج إعدادات للبحث عنها في `param_grids`.",
            "secret": "Dummy and Linear Regression skip GridSearchCV."
          },
          {
            "line_no": 13,
            "code": "        grid = GridSearchCV(pipe, param_grids[name], cv=5, scoring='neg_mean_squared_error', n_jobs=-1).fit(X_train, y_train)",
            "en": "Run 5-fold `GridSearchCV` minimizing MSE (`neg_mean_squared_error` because sklearn always maximizes scores) across all CPU cores (`n_jobs=-1`), fitted ONLY on `X_train, y_train`.",
            "ar": "تشغيل البحث الشبكي بـ 5 طيّات لتقليل MSE باستخدام كل أنوية المعالج على بيانات التدريب فقط.",
            "secret": "Why negative MSE? scikit-learn follows 'higher score = better', so it flips error to negative!"
          },
          {
            "line_no": 14,
            "code": "        tuned_models[name] = grid.best_estimator_",
            "en": "Save the single best winning Pipeline (`grid.best_estimator_`) into `tuned_models[name]`.",
            "ar": "حفظ أفضل أنبوب فائز في `tuned_models[name]`.",
            "secret": "Already refitted on 100% of `X_train, y_train` automatically (`refit=True` by default)."
          },
          {
            "line_no": 15,
            "code": "        print(f\"{name} Best Params: {grid.best_params_}\")",
            "en": "Print the winning hyperparameters for this model.",
            "ar": "طباعة أفضل إعدادات وجدها البحث لهذا النموذج.",
            "secret": "Helps verify tuning didn't hit the edge of our search range."
          },
          {
            "line_no": 16,
            "code": "    else:",
            "en": "For untuned models (Dummy & Linear Regression), go to the `else` branch.",
            "ar": "بالنسبة للنماذج التي بدون بحث إعدادات (Dummy وLinear Regression).",
            "secret": "They don't have a grid to search."
          },
          {
            "line_no": 17,
            "code": "        tuned_models[name] = pipe.fit(X_train, y_train)",
            "en": "Fit the Pipeline directly on the full training data and save it.",
            "ar": "تدريب الأنبوب مباشرة على بيانات التدريب وحفظه.",
            "secret": "Still wrapped in `Pipeline` so preprocessing stays identical."
          }
        ]
      },
      {
        "cell_index": 11,
        "title_en": "Cell 11 — Evaluating & Comparing All Models",
        "title_ar": "الخلية 11 — تقييم ومقارنة جميع النماذج",
        "raw_code": "results = []\nfor name, model in tuned_models.items():\n    cv_rmse = np.sqrt(-cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error').mean())\n    preds = model.predict(X_test)\n\n    results.append({\n        'Model': name,\n        'CV RMSE': cv_rmse,\n        'Test RMSE': np.sqrt(mean_squared_error(y_test, preds)),\n        'Test MAE': mean_absolute_error(y_test, preds),\n        'Test R2': r2_score(y_test, preds),\n        'Test MAPE (%)': np.mean(np.abs((y_test - preds) / y_test)) * 100\n    })\n\nsummary_df = pd.DataFrame(results).sort_values(by='Test RMSE')\ndisplay(summary_df)",
        "lines": [
          {
            "line_no": 1,
            "code": "results = []",
            "en": "Initialize an empty list `results` to collect one metric row per model.",
            "ar": "إنشاء قائمة فارغة `results` لجمع نتائج كل نموذج كصف.",
            "secret": "Lists of dicts convert cleanly into a `pandas.DataFrame`."
          },
          {
            "line_no": 2,
            "code": "for name, model in tuned_models.items():",
            "en": "Loop over all 7 trained pipelines in `tuned_models`.",
            "ar": "المرور على كل النماذج السبعة المدربة في `tuned_models`.",
            "secret": "Computes both CV validation error and unseen test error."
          },
          {
            "line_no": 3,
            "code": "    cv_rmse = np.sqrt(-cross_val_score(model, X_train, y_train, cv=5, scoring='neg_mean_squared_error').mean())",
            "en": "Compute 5-fold cross-validated RMSE on `X_train, y_train`: negate negative MSE, average across 5 folds, then take square root.",
            "ar": "حساب جذر متوسط مربع الخطأ (RMSE) بالتحقق المتقاطع 5 مرات على بيانات التدريب.",
            "secret": "The minus sign `-cross_val_score(...)` flips negative MSE back to positive before `sqrt`."
          },
          {
            "line_no": 4,
            "code": "    preds = model.predict(X_test)",
            "en": "Predict disease progression on the unseen held-out test patients (`X_test`).",
            "ar": "توقع تطور المرض لمرضى الاختبار الذين لم يرهم النموذج من قبل (`X_test`).",
            "secret": "First time the models ever touch `X_test`!"
          },
          {
            "line_no": 6,
            "code": "    results.append({",
            "en": "Start appending a dictionary of metrics for this model.",
            "ar": "بدء إضافة قاموس المقاييس لهذا النموذج إلى القائمة.",
            "secret": "Stores 6 columns for clean comparison."
          },
          {
            "line_no": 7,
            "code": "        'Model': name,",
            "en": "Store the model's display name.",
            "ar": "حفظ اسم النموذج.",
            "secret": "Used later to filter out `'Dummy Baseline'`."
          },
          {
            "line_no": 8,
            "code": "        'CV RMSE': cv_rmse,",
            "en": "Store the 5-fold CV RMSE (lower is better).",
            "ar": "حفظ خطأ CV RMSE (الأقل هو الأفضل).",
            "secret": "Measures stability across different slices of training data."
          },
          {
            "line_no": 9,
            "code": "        'Test RMSE': np.sqrt(mean_squared_error(y_test, preds)),",
            "en": "Store Test RMSE = `sqrt(mean((actual - pred)^2))` (penalizes large errors heavily).",
            "ar": "حفظ خطأ Test RMSE الذي يعاقب الأخطاء الكبيرة بشكل أكبر.",
            "secret": "Same units as disease progression. SVR achieves `52.36` here."
          },
          {
            "line_no": 10,
            "code": "        'Test MAE': mean_absolute_error(y_test, preds),",
            "en": "Store Test MAE = average absolute difference `|actual - pred|`.",
            "ar": "حفظ خطأ Test MAE وهو متوسط الفرق المطلق بين الحقيقي والمتوقع.",
            "secret": "Easy to explain to doctors: 'on average we're off by ~42 points'."
          },
          {
            "line_no": 11,
            "code": "        'Test R2': r2_score(y_test, preds),",
            "en": "Store Test R² (1.0 = perfect, 0.0 = just guessing average, negative = worse than average).",
            "ar": "حفظ معامل التحديد R² (1.0 مثالي، 0.0 مثل توقع المتوسط، سالب أسوأ).",
            "secret": "SVR achieves `0.4825`, meaning ~48% of the variance is explained."
          },
          {
            "line_no": 12,
            "code": "        'Test MAPE (%)': np.mean(np.abs((y_test - preds) / y_test)) * 100",
            "en": "Store Test MAPE (%) = mean absolute percentage error relative to actual value.",
            "ar": "حفظ نسبة الخطأ المئوية المتوسطة (MAPE %).",
            "secret": "Caution: divides by `y_test`, so very small actual values inflate MAPE."
          },
          {
            "line_no": 13,
            "code": "    })",
            "en": "Close the dict and `.append()` call.",
            "ar": "إغلاق القاموس وإضافته إلى القائمة.",
            "secret": "Repeated for all 7 models."
          },
          {
            "line_no": 15,
            "code": "summary_df = pd.DataFrame(results).sort_values(by='Test RMSE')",
            "en": "Turn `results` into a DataFrame and sort ascending by `Test RMSE` (best model on top!).",
            "ar": "تحويل النتائج إلى جدول وترتيبها تصاعدياً حسب `Test RMSE` (الأفضل في الأعلى).",
            "secret": "Sorting by lowest error puts the winner at row `0`."
          },
          {
            "line_no": 16,
            "code": "display(summary_df)",
            "en": "Display the comparison table cleanly in the notebook.",
            "ar": "عرض جدول المقارنة بشكل مرتب في الدفتر.",
            "secret": "Replaced with `print(summary_df.to_string(index=False))` in our `.py` script."
          }
        ]
      },
      {
        "cell_index": 13,
        "title_en": "Cell 13 — Diagnostic Plots (Residuals & Actual vs Predicted)",
        "title_ar": "الخلية 13 — رسوم التشخيص (الأخطاء والحقيقي مقابل المتوقع)",
        "raw_code": "best_name = summary_df.query(\"Model != 'Dummy Baseline'\").iloc[0]['Model']\nbest_model = tuned_models[best_name]\npreds = best_model.predict(X_test)\n\nfig, axes = plt.subplots(1, 2, figsize=(15, 5))\nsns.scatterplot(x=preds, y=y_test - preds, ax=axes[0], color='purple').set(title=f'Residuals vs Predicted ({best_name})', xlabel='Predicted', ylabel='Residuals')\naxes[0].axhline(0, color='red', linestyle='--')\n\nsns.scatterplot(x=y_test, y=preds, ax=axes[1], color='green').set(title=f'Actual vs Predicted ({best_name})', xlabel='Actual', ylabel='Predicted')\naxes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')\nplt.tight_layout()\nplt.show()",
        "lines": [
          {
            "line_no": 1,
            "code": "best_name = summary_df.query(\"Model != 'Dummy Baseline'\").iloc[0]['Model']",
            "en": "Filter out `'Dummy Baseline'` and pick the model name at row 0 (lowest Test RMSE = winner).",
            "ar": "استبعاد النموذج المرجعي `'Dummy Baseline'` واختيار اسم أفضل نموذج في الصف الأول.",
            "secret": "Here `best_name` selects `'SVR'`."
          },
          {
            "line_no": 2,
            "code": "best_model = tuned_models[best_name]",
            "en": "Retrieve the fitted winning Pipeline object from `tuned_models`.",
            "ar": "استرجاع النموذج الفائز المدرب من قاموس `tuned_models`.",
            "secret": "Ready to make predictions and run diagnostics."
          },
          {
            "line_no": 3,
            "code": "preds = best_model.predict(X_test)",
            "en": "Generate test predictions from the winning model.",
            "ar": "توليد توقعات النموذج الفائز على بيانات الاختبار.",
            "secret": "Used for both residual and actual-vs-predicted plots."
          },
          {
            "line_no": 5,
            "code": "fig, axes = plt.subplots(1, 2, figsize=(15, 5))",
            "en": "Create a 1×2 side-by-side figure (15×5 inches).",
            "ar": "إنشاء شكل يحتوي على رسمين متجاورين بحجم 15×5 بوصة.",
            "secret": "Left = error pattern check; Right = prediction accuracy check."
          },
          {
            "line_no": 6,
            "code": "sns.scatterplot(x=preds, y=y_test - preds, ax=axes[0], color='purple').set(title=f'Residuals vs Predicted ({best_name})', xlabel='Predicted', ylabel='Residuals')",
            "en": "Left plot: scatter Residuals (`y_test - preds`) on y-axis vs Predicted (`preds`) on x-axis in purple.",
            "ar": "الرسم الأيسر: الأخطاء (الحقيقي - المتوقع) مقابل القيمة المتوقعة باللون البنفسجي.",
            "secret": "Good model = random cloud around 0 with NO curved pattern or funnel shape!"
          },
          {
            "line_no": 7,
            "code": "axes[0].axhline(0, color='red', linestyle='--')",
            "en": "Draw a dashed red horizontal line at `y = 0` representing zero error.",
            "ar": "رسم خط أحمر متقطع عند الصفر يمثل انعدام الخطأ.",
            "secret": "Points above 0 = model guessed too low; below 0 = guessed too high."
          },
          {
            "line_no": 9,
            "code": "sns.scatterplot(x=y_test, y=preds, ax=axes[1], color='green').set(title=f'Actual vs Predicted ({best_name})', xlabel='Actual', ylabel='Predicted')",
            "en": "Right plot: scatter Actual (`y_test`) vs Predicted (`preds`) in green.",
            "ar": "الرسم الأيمن: القيمة الحقيقية مقابل المتوقعة باللون الأخضر.",
            "secret": "Tighter cluster along the diagonal = stronger predictions."
          },
          {
            "line_no": 10,
            "code": "axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')",
            "en": "Draw a dashed red diagonal line from min to max representing PERFECT predictions (`pred == actual`).",
            "ar": "رسم خط قطري أحمر متقطع يمثل التوقع المثالي (المتوقع = الحقيقي).",
            "secret": "Any dot sitting right on this line had 0 error!"
          },
          {
            "line_no": 11,
            "code": "plt.tight_layout()",
            "en": "Adjust layout spacing cleanly.",
            "ar": "ترتيب المسافات بين الرسمين.",
            "secret": "Prevents overlapping axes."
          },
          {
            "line_no": 12,
            "code": "plt.show()",
            "en": "Show the diagnostic figure.",
            "ar": "عرض رسم التشخيص.",
            "secret": "Helps visually spot bias or extreme outliers."
          }
        ]
      },
      {
        "cell_index": 14,
        "title_en": "Cell 14 — Permutation Feature Importance",
        "title_ar": "الخلية 14 — أهمية الخصائص بطريقة التبديل",
        "raw_code": "imp = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=42)\nidx = imp.importances_mean.argsort()[::-1]\n\nplt.figure(figsize=(10, 6))\nsns.barplot(x=imp.importances_mean[idx], y=X.columns[idx], hue=X.columns[idx], palette='viridis', legend=False)\nplt.title(f'Permutation Feature Importance ({best_name})')\nplt.xlabel('Mean Importance Decrease')\nplt.show()",
        "lines": [
          {
            "line_no": 1,
            "code": "imp = permutation_importance(best_model, X_test, y_test, n_repeats=10, random_state=42)",
            "en": "Compute permutation feature importance on the test set by shuffling each column `10` times (`n_repeats=10`) with fixed seed `42`.",
            "ar": "حساب أهمية كل خاصية على بيانات الاختبار عبر خلط قيمها 10 مرات وملاحظة مقدار تراجع الأداء.",
            "secret": "If shuffling a column hurts the score badly, that column is super important (`bmi` and `s5` lead!)."
          },
          {
            "line_no": 2,
            "code": "idx = imp.importances_mean.argsort()[::-1]",
            "en": "Sort feature indices from highest importance to lowest (`[::-1]` reverses ascending order).",
            "ar": "ترتيب أرقام الأعمدة من الأكثر أهمية إلى الأقل (`[::-1]` تعكس الترتيب).",
            "secret": "`argsort()` sorts low→high; `[::-1]` flips it to high→low."
          },
          {
            "line_no": 4,
            "code": "plt.figure(figsize=(10, 6))",
            "en": "Create a new single figure (10 inches wide × 6 inches tall).",
            "ar": "إنشاء شكل جديد بحجم 10×6 بوصة.",
            "secret": "Tall enough for all 10 feature names to breathe comfortably."
          },
          {
            "line_no": 5,
            "code": "sns.barplot(x=imp.importances_mean[idx], y=X.columns[idx], hue=X.columns[idx], palette='viridis', legend=False)",
            "en": "Draw a horizontal bar chart colored with the `viridis` palette (`legend=False` hides redundant legend).",
            "ar": "رسم مخطط أعمدة أفقية بتدرج لوني `viridis` مع إخفاء مفتاح الألوان الزائد.",
            "secret": "`hue=X.columns[idx]` satisfies newer Seaborn's requirement when passing `palette`."
          },
          {
            "line_no": 6,
            "code": "plt.title(f'Permutation Feature Importance ({best_name})')",
            "en": "Set chart title showing which model's importances are plotted.",
            "ar": "تحديد عنوان المخطط متضمناً اسم النموذج الفائز.",
            "secret": "Displays `Permutation Feature Importance (SVR)`."
          },
          {
            "line_no": 7,
            "code": "plt.xlabel('Mean Importance Decrease')",
            "en": "Label the x-axis as Mean Importance Decrease.",
            "ar": "تسمية المحور الأفقي بمتوسط هبوط الأهمية.",
            "secret": "Larger bar = bigger drop in accuracy when that feature is scrambled."
          },
          {
            "line_no": 8,
            "code": "plt.show()",
            "en": "Show the final feature importance chart.",
            "ar": "عرض مخطط أهمية الخصائص.",
            "secret": "Also helpful clinically: tells doctors which measurements drive the risk!"
          }
        ]
      }
    ]
  },
  {
    "id": "project2",
    "badge": "Project 2 · Classification",
    "title_en": "Breast Cancer Diagnosis",
    "title_ar": "تشخيص سرطان الثدي (تصنيف ثنائي)",
    "subtitle_en": "Every single line of project2_classification.ipynb explained in simple English & Arabic — plus every number and hidden detail.",
    "subtitle_ar": "شرح كل سطر من ملف project2_classification.ipynb بالإنجليزية والعربية البسيطة مع توضيح كل رقم وكل سر تقني.",
    "problem_en": "We have 569 breast tissue biopsies (Wisconsin dataset) with 30 measurements of cell nuclei shape/size. We classify each lump as 0 = Malignant (cancer) or 1 = Benign (not cancer). Missing a real cancer is far worse than a false alarm, so we track Recall & Macro F1 closely.",
    "problem_ar": "لدينا 569 عينة نسيج ثدي (بيانات ويسكونسن) تحتوي على 30 قياساً لشكل وحجم أنوية الخلايا. نصنّف كل عينة إلى 0 = خبيث (سرطان) أو 1 = حميد (غير سرطاني). تفويت سرطان حقيقي أخطر بكثير من الإنذار الكاذب، لذلك نراقب الاسترجاع (Recall) وF1 عن كثب.",
    "pdf_name": "Project2_Classification_Explanation.pdf",
    "key_numbers": [
      [
        "569 × 31",
        "569 biopsies and 31 columns (30 numeric cell measurements + 1 diagnosis target).",
        "569 عينة و31 عموداً (30 قياساً رقمياً للخلايا + عمود التشخيص)."
      ],
      [
        "0 / 1",
        "0 = Malignant (cancer, ~37%), 1 = Benign (not cancer, ~63%).",
        "0 = خبيث (سرطان ~37%)، 1 = حميد (غير سرطاني ~63%)."
      ],
      [
        "stratify=y",
        "Keeps the EXACT same 37%/63% class balance in both train and test splits!",
        "يحافظ على نفس نسبة الفئتين (37% / 63%) في التدريب والاختبار بالضبط!"
      ],
      [
        "probability=True",
        "Enables SVC to output probability estimates (`predict_proba`) for confidence.",
        "يسمح لنموذج SVC بحساب احتمالات الثقة عبر `predict_proba`."
      ],
      [
        "average='macro'",
        "Treats Malignant and Benign EQUALLY so the majority class can't hide mistakes.",
        "يعطي الفئتين نفس الوزن حتى لا تخفي الفئة الأكبر أخطاء الفئة الأصغر."
      ],
      [
        "zero_division=0",
        "Returns 0 instead of crashing/warning if a model (like Dummy) never predicts a class.",
        "يعيد 0 بدلاً من التحذير أو الخطأ إذا لم يتوقع نموذج (مثل Dummy) إحدى الفئتين."
      ]
    ],
    "cells": [
      {
        "cell_index": 1,
        "title_en": "Cell 1 — Importing Libraries",
        "title_ar": "الخلية 1 — استيراد المكتبات",
        "raw_code": "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.dummy import DummyClassifier\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.neighbors import KNeighborsClassifier\nfrom sklearn.tree import DecisionTreeClassifier\nfrom sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\nfrom sklearn.svm import SVC\nfrom sklearn.model_selection import GridSearchCV",
        "lines": [
          {
            "line_no": 1,
            "code": "import pandas as pd",
            "en": "Import pandas (`pd`) for tables and reading the breast cancer CSV.",
            "ar": "استيراد pandas للتعامل مع الجداول وقراءة ملف CSV.",
            "secret": "Core tool for DataFrames."
          },
          {
            "line_no": 2,
            "code": "import numpy as np",
            "en": "Import numpy (`np`) for numerical arrays and math.",
            "ar": "استيراد numpy للعمليات الرياضية والمصفوفات.",
            "secret": "Used behind the scenes by pandas and sklearn."
          },
          {
            "line_no": 3,
            "code": "import matplotlib.pyplot as plt",
            "en": "Import matplotlib.pyplot (`plt`) to draw and display figures.",
            "ar": "استيراد matplotlib.pyplot لإنشاء وعرض الرسوم البيانية.",
            "secret": "Manages figure sizing, titles, and layout."
          },
          {
            "line_no": 4,
            "code": "import seaborn as sns",
            "en": "Import seaborn (`sns`) for clean statistical charts.",
            "ar": "استيراد seaborn لرسم مخططات إحصائية واضحة وجذابة.",
            "secret": "Used for countplot, histplot, and heatmap."
          },
          {
            "line_no": 5,
            "code": "from sklearn.model_selection import train_test_split",
            "en": "Import `train_test_split` to split biopsies into train and test sets.",
            "ar": "استيراد `train_test_split` لتقسيم العينات إلى تدريب واختبار.",
            "secret": "We'll pass `stratify=y` so both splits match class balance."
          },
          {
            "line_no": 6,
            "code": "from sklearn.preprocessing import StandardScaler",
            "en": "Import `StandardScaler` to scale all 30 features to mean=0, std=1.",
            "ar": "استيراد `StandardScaler` لتوحيد مقياس الخصائص الثلاثين بمتوسط 0 وانحراف معياري 1.",
            "secret": "Vital because `mean area` is ~1000 while `mean smoothness` is ~0.09!"
          },
          {
            "line_no": 7,
            "code": "from sklearn.dummy import DummyClassifier",
            "en": "Import `DummyClassifier` — baseline guessing the most common class.",
            "ar": "استيراد `DummyClassifier` كنموذج مرجعي يتوقع الفئة الأكثر تكراراً دائماً.",
            "secret": "Gets 63.2% accuracy just by saying 'Benign' to everyone!"
          },
          {
            "line_no": 8,
            "code": "from sklearn.linear_model import LogisticRegression",
            "en": "Import `LogisticRegression` — linear classifier predicting class probabilities.",
            "ar": "استيراد `LogisticRegression` للتصنيف الخطي وحساب احتمالات الفئتين.",
            "secret": "Despite 'Regression' in the name, it is a CLASSIFICATION algorithm!"
          },
          {
            "line_no": 9,
            "code": "from sklearn.neighbors import KNeighborsClassifier",
            "en": "Import `KNeighborsClassifier` (KNN) — votes using the closest K biopsies.",
            "ar": "استيراد `KNeighborsClassifier` للتصويت بين أقرب K عينات مشابهة.",
            "secret": "Depends heavily on `StandardScaler`."
          },
          {
            "line_no": 10,
            "code": "from sklearn.tree import DecisionTreeClassifier",
            "en": "Import `DecisionTreeClassifier` — learns a tree of yes/no rules.",
            "ar": "استيراد `DecisionTreeClassifier` لتعلم شجرة قواعد نعم/لا.",
            "secret": "Tuned with `max_depth` and `min_samples_split`."
          },
          {
            "line_no": 11,
            "code": "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier",
            "en": "Import `RandomForestClassifier` (many trees voting) and `GradientBoostingClassifier` (sequential error correction).",
            "ar": "استيراد الغابة العشوائية والتعزيز المتدرج للتصنيف.",
            "secret": "Strong tree-based ensembles that don't strictly need scaling."
          },
          {
            "line_no": 12,
            "code": "from sklearn.svm import SVC",
            "en": "Import `SVC` (Support Vector Classifier) — draws the widest boundary between classes.",
            "ar": "استيراد `SVC` الذي يرسم أوسع حد فاصل ممكن بين الفئتين.",
            "secret": "Ties for #1 accuracy here (`98.25%`) alongside Logistic Regression!"
          },
          {
            "line_no": 13,
            "code": "from sklearn.model_selection import GridSearchCV",
            "en": "Import `GridSearchCV` to test parameter combinations with cross-validation.",
            "ar": "استيراد `GridSearchCV` للبحث عن أفضل إعدادات النماذج عبر التحقق المتقاطع.",
            "secret": "Prevents tuning blindly on the test set."
          }
        ]
      },
      {
        "cell_index": 2,
        "title_en": "Cell 2 — Loading & Cleaning the Dataset",
        "title_ar": "الخلية 2 — تحميل البيانات وتنظيفها",
        "raw_code": "df = pd.read_csv('/content/breast_cancer.csv')\n\n\ndisplay(df.head())\ndf.info()\nprint(df.isnull().sum())\ndf = df.drop_duplicates()\nprint(f\"\\nShape after dropping duplicates: {df.shape}\")",
        "lines": [
          {
            "line_no": 1,
            "code": "df = pd.read_csv('/content/breast_cancer.csv')",
            "en": "Read the Wisconsin breast cancer CSV from Colab's `/content/` folder.",
            "ar": "قراءة ملف سرطان الثدي من مجلد `/content/` في Colab.",
            "secret": "Locally we load `Project 2/data/breast_cancer.csv`."
          },
          {
            "line_no": 4,
            "code": "display(df.head())",
            "en": "Display the first 5 rows in a formatted notebook table.",
            "ar": "عرض أول 5 صفوف من البيانات كجدول مرتب.",
            "secret": "Shows 30 cell features + `diagnosis` column."
          },
          {
            "line_no": 5,
            "code": "df.info()",
            "en": "Print column names, non-null counts, data types (`float64`/`int64`), and memory size.",
            "ar": "طباعة أسماء الأعمدة وأنواع البيانات وعدد القيم غير الفارغة وحجم الذاكرة.",
            "secret": "Quick health check: 569 rows, 30 floats, 1 integer target."
          },
          {
            "line_no": 6,
            "code": "print(df.isnull().sum())",
            "en": "Count missing (`NaN`) values per column.",
            "ar": "حساب عدد القيم المفقودة في كل عمود.",
            "secret": "All columns have `0` missing values — no imputation needed!"
          },
          {
            "line_no": 7,
            "code": "df = df.drop_duplicates()",
            "en": "Remove any exact duplicate rows from the dataset.",
            "ar": "إزالة أي صفوف مكررة تماماً من البيانات.",
            "secret": "Duplicates can leak identical rows into both train and test sets."
          },
          {
            "line_no": 8,
            "code": "print(f\"\\nShape after dropping duplicates: {df.shape}\")",
            "en": "Print dataset shape after dropping duplicates.",
            "ar": "طباعة أبعاد البيانات بعد إزالة المكررات.",
            "secret": "Still `(569, 31)` — meaning there were zero duplicates."
          }
        ]
      },
      {
        "cell_index": 4,
        "title_en": "Cell 4 — Target & Feature Distribution Plots",
        "title_ar": "الخلية 4 — رسوم توزيع الفئات والخصائص",
        "raw_code": "plt.figure(figsize=(2, 4))\nsns.countplot(x='diagnosis', data=df, palette='Set2', hue='diagnosis', legend=False)\nplt.title('Target Class Distribution (0 = Malignant, 1 = Benign)')\nplt.xlabel('Diagnosis Class')\nplt.ylabel('Count')\nplt.show()\n\nfig, axes = plt.subplots(1, 2, figsize=(12, 5))\nsns.histplot(df['mean radius'], kde=True, ax=axes[0], color='skyblue')\naxes[0].set_title('Distribution of Mean Radius')\nsns.histplot(df['mean texture'], kde=True, ax=axes[1], color='salmon')\naxes[1].set_title('Distribution of Mean Texture')\nplt.tight_layout()\nplt.show()",
        "lines": [
          {
            "line_no": 1,
            "code": "plt.figure(figsize=(2, 4))",
            "en": "Create a tall narrow figure (`2` inches wide × `4` inches tall) for the class count bar chart.",
            "ar": "إنشاء شكل رفيع وطويل بحجم 2×4 بوصة لرسم عدد كل فئة.",
            "secret": "Compact width fits just 2 bars cleanly."
          },
          {
            "line_no": 2,
            "code": "sns.countplot(x='diagnosis', data=df, palette='Set2', hue='diagnosis', legend=False)",
            "en": "Plot how many Malignant (`0`) vs Benign (`1`) biopsies exist using `Set2` colors.",
            "ar": "رسم عدد عينات الفئة 0 (خبيث) مقابل الفئة 1 (حميد) بألوان `Set2`.",
            "secret": "`hue='diagnosis', legend=False` avoids Seaborn deprecation warnings."
          },
          {
            "line_no": 3,
            "code": "plt.title('Target Class Distribution (0 = Malignant, 1 = Benign)')",
            "en": "Add a descriptive title explaining `0 = Malignant` and `1 = Benign`.",
            "ar": "إضافة عنوان يوضح أن 0 = خبيث و1 = حميد.",
            "secret": "Never forget which class is 0 and which is 1!"
          },
          {
            "line_no": 4,
            "code": "plt.xlabel('Diagnosis Class')",
            "en": "Label the horizontal axis as Diagnosis Class.",
            "ar": "تسمية المحور الأفقي بفئة التشخيص.",
            "secret": "Shows `0` and `1` ticks."
          },
          {
            "line_no": 5,
            "code": "plt.ylabel('Count')",
            "en": "Label the vertical axis as Count.",
            "ar": "تسمية المحور العمودي بالعدد.",
            "secret": "Shows ~212 malignant and ~357 benign samples."
          },
          {
            "line_no": 6,
            "code": "plt.show()",
            "en": "Display the class distribution chart.",
            "ar": "عرض مخطط توزيع الفئات.",
            "secret": "Shows mild class imbalance (~37% vs ~63%)."
          },
          {
            "line_no": 8,
            "code": "fig, axes = plt.subplots(1, 2, figsize=(12, 5))",
            "en": "Create a 1×2 figure (`12×5`) for two side-by-side feature distributions.",
            "ar": "إنشاء شكل برسمين متجاورين بحجم 12×5 بوصة.",
            "secret": "Compares two intuitive cell traits."
          },
          {
            "line_no": 9,
            "code": "sns.histplot(df['mean radius'], kde=True, ax=axes[0], color='skyblue')",
            "en": "Left plot: histogram + KDE curve of `mean radius` in sky blue.",
            "ar": "الرسم الأيسر: توزيع `mean radius` (متوسط نصف القطر) بالأزرق السماوي.",
            "secret": "Notice the slight right tail (larger tumors are often malignant)."
          },
          {
            "line_no": 10,
            "code": "axes[0].set_title('Distribution of Mean Radius')",
            "en": "Set title of the left subplot.",
            "ar": "تحديد عنوان الرسم الأيسر.",
            "secret": "Clear human-readable label."
          },
          {
            "line_no": 11,
            "code": "sns.histplot(df['mean texture'], kde=True, ax=axes[1], color='salmon')",
            "en": "Right plot: histogram + KDE curve of `mean texture` in salmon.",
            "ar": "الرسم الأيمن: توزيع `mean texture` (متوسط خشونة السطح) باللون السلموني.",
            "secret": "Roughly bell-shaped with slight right skew."
          },
          {
            "line_no": 12,
            "code": "axes[1].set_title('Distribution of Mean Texture')",
            "en": "Set title of the right subplot.",
            "ar": "تحديد عنوان الرسم الأيمن.",
            "secret": "Clear human-readable label."
          },
          {
            "line_no": 13,
            "code": "plt.tight_layout()",
            "en": "Adjust spacing so titles and axis labels don't overlap.",
            "ar": "ترتيب المسافات تلقائياً لمنع تداخل العناوين.",
            "secret": "Clean presentation."
          },
          {
            "line_no": 14,
            "code": "plt.show()",
            "en": "Display both feature distribution histograms.",
            "ar": "عرض مخططي التوزيع.",
            "secret": "Useful for checking outliers and skewness."
          }
        ]
      },
      {
        "cell_index": 5,
        "title_en": "Cell 5 — Correlation Heatmap (First 10 Features)",
        "title_ar": "الخلية 5 — الخريطة الحرارية للارتباط",
        "raw_code": "plt.figure(figsize=(10, 8))\nsubset_cols = df.columns[:10].tolist() + ['diagnosis']\nsns.heatmap(df[subset_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', square=True)\nplt.title('Correlation Heatmap (Selected Features)')\nplt.show()",
        "lines": [
          {
            "line_no": 1,
            "code": "plt.figure(figsize=(10, 8))",
            "en": "Create a square-ish figure (`10×8` inches) so an 11×11 correlation grid is readable.",
            "ar": "إنشاء شكل بحجم 10×8 بوصة لتظهر مصفوفة الارتباط بوضوح.",
            "secret": "Bigger size keeps all `.2f` numbers legible."
          },
          {
            "line_no": 2,
            "code": "subset_cols = df.columns[:10].tolist() + ['diagnosis']",
            "en": "Pick just the first 10 feature columns plus `'diagnosis'` (because a 31×31 grid is too cramped).",
            "ar": "اختيار أول 10 خصائص فقط بالإضافة إلى عمود `'diagnosis'` حتى لا يصبح الجدول مزدحماً.",
            "secret": "Slice `[:10]` selects columns 0–9 (the 'mean' measurements)."
          },
          {
            "line_no": 3,
            "code": "sns.heatmap(df[subset_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', square=True)",
            "en": "Plot correlation heatmap with numbers (`annot=True`), 2 decimals (`fmt='.2f'`), `coolwarm` colors, and square cells (`square=True`).",
            "ar": "رسم الخريطة الحرارية للارتباط مع الأرقام وبمربعات متساوية الأضلاع.",
            "secret": "Strong negative correlation with `diagnosis=1 (Benign)` means bigger value = more likely Malignant (`0`)!"
          },
          {
            "line_no": 4,
            "code": "plt.title('Correlation Heatmap (Selected Features)')",
            "en": "Add title explaining only selected features are shown.",
            "ar": "إضافة عنوان يوضح أن المخطط يعرض خصائص مختارة.",
            "secret": "Clear labeling prevents confusion."
          },
          {
            "line_no": 5,
            "code": "plt.show()",
            "en": "Show the correlation heatmap.",
            "ar": "عرض الخريطة الحرارية.",
            "secret": "`mean concave points`, `mean radius`, `mean perimeter`, and `mean area` correlate strongly!"
          }
        ]
      },
      {
        "cell_index": 6,
        "title_en": "Cell 6 — Stratified Split & Feature Scaling",
        "title_ar": "الخلية 6 — التقسيم الطبقي وتوحيد المقياس",
        "raw_code": "X = df.drop(columns=['diagnosis'])\ny = df['diagnosis']\n\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n\nscaler = StandardScaler()\nX_train_scaled = scaler.fit_transform(X_train)\nX_test_scaled = scaler.transform(X_test)\n\nprint(\"Data successfully split and scaled.\")\nprint(f\"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}\")",
        "lines": [
          {
            "line_no": 1,
            "code": "X = df.drop(columns=['diagnosis'])",
            "en": "Separate features `X` by dropping the target column `'diagnosis'`.",
            "ar": "فصل الخصائص `X` بحذف عمود الهدف `'diagnosis'`.",
            "secret": "Contains all 30 numeric cell measurements."
          },
          {
            "line_no": 2,
            "code": "y = df['diagnosis']",
            "en": "Store the binary label vector `y` (`0` or `1`).",
            "ar": "حفظ عمود الهدف `y` الذي يحتوي على القيم 0 أو 1.",
            "secret": "Used as ground truth for training and evaluation."
          },
          {
            "line_no": 4,
            "code": "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)",
            "en": "Split 80% train (`455`) / 20% test (`114`) with fixed seed `42` and `stratify=y` to keep exact class ratios.",
            "ar": "تقسيم البيانات 80% تدريب (455) و20% اختبار (114) مع `stratify=y` للحفاظ على نفس نسبة الفئتين.",
            "secret": "Always use `stratify=y` in classification so test splits don't accidentally get too few positives!"
          },
          {
            "line_no": 6,
            "code": "scaler = StandardScaler()",
            "en": "Create a `StandardScaler` object.",
            "ar": "إنشاء كائن `StandardScaler` لتوحيد مقياس الأرقام.",
            "secret": "Will learn mean and std ONLY from `X_train`."
          },
          {
            "line_no": 7,
            "code": "X_train_scaled = scaler.fit_transform(X_train)",
            "en": "Learn scaling parameters on `X_train` AND transform `X_train`.",
            "ar": "تعلّم المتوسط والانحراف من التدريب فقط ثم تحويل `X_train`.",
            "secret": "Never call `fit_transform` on `X_test` — that would be data leakage!"
          },
          {
            "line_no": 8,
            "code": "X_test_scaled = scaler.transform(X_test)",
            "en": "Transform `X_test` using the EXACT same mean/std learned from `X_train`.",
            "ar": "تحويل `X_test` بنفس المتوسط والانحراف المتعلَّمين من التدريب فقط.",
            "secret": "Keeps the test set genuinely unseen."
          },
          {
            "line_no": 10,
            "code": "print(\"Data successfully split and scaled.\")",
            "en": "Print confirmation message.",
            "ar": "طباعة رسالة تأكيد بنجاح التقسيم والتوحيد.",
            "secret": "Quick sanity check."
          },
          {
            "line_no": 11,
            "code": "print(f\"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}\")",
            "en": "Print shapes of `X_train` and `X_test` to confirm split sizes.",
            "ar": "طباعة أبعاد `X_train` و`X_test` للتأكد من صحة التقسيم.",
            "secret": "Expect `(455, 30)` and `(114, 30)`."
          }
        ]
      },
      {
        "cell_index": 8,
        "title_en": "Cell 8 — Training & Tuning 7 Classification Models",
        "title_ar": "الخلية 8 — تدريب وضبط 7 نماذج تصنيف",
        "raw_code": "models = {}\n\nmodels['Dummy'] = DummyClassifier(strategy='most_frequent').fit(X_train_scaled, y_train)\n\nmodels['Logistic Regression'] = LogisticRegression(random_state=42).fit(X_train_scaled, y_train)\n\nknn_param_grid = {'n_neighbors': [3, 5, 7, 9, 11], 'weights': ['uniform', 'distance']}\nknn_grid = GridSearchCV(KNeighborsClassifier(), knn_param_grid, cv=5, scoring='accuracy')\nknn_grid.fit(X_train_scaled, y_train)\nmodels['K-Neighbors (Tuned)'] = knn_grid.best_estimator_\nprint(f\"Best KNN Params: {knn_grid.best_params_}\")\n\ndt_param_grid = {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]}\ndt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42), dt_param_grid, cv=5, scoring='accuracy')\ndt_grid.fit(X_train_scaled, y_train)\nmodels['Decision Tree (Tuned)'] = dt_grid.best_estimator_\nprint(f\"Best Decision Tree Params: {dt_grid.best_params_}\")\n\nmodels['Random Forest'] = RandomForestClassifier(random_state=42).fit(X_train_scaled, y_train)\n\nmodels['Gradient Boosting'] = GradientBoostingClassifier(random_state=42).fit(X_train_scaled, y_train)\n\nmodels['Support Vector Machine'] = SVC(probability=True, random_state=42).fit(X_train_scaled, y_train)",
        "lines": [
          {
            "line_no": 1,
            "code": "models = {}",
            "en": "Create an empty dictionary `models` to hold all 7 trained classifiers.",
            "ar": "إنشاء قاموس فارغ `models` لحفظ جميع النماذج السبعة المدربة.",
            "secret": "Makes evaluation loops clean and uniform."
          },
          {
            "line_no": 3,
            "code": "models['Dummy'] = DummyClassifier(strategy='most_frequent').fit(X_train_scaled, y_train)",
            "en": "Train DummyClassifier (`most_frequent`) — always guesses Benign (`1`).",
            "ar": "تدريب النموذج المرجعي الذي يتوقع الفئة الأكثر تكراراً (حميد) دائماً.",
            "secret": "Sets the naive accuracy floor: `63.16%`."
          },
          {
            "line_no": 5,
            "code": "models['Logistic Regression'] = LogisticRegression(random_state=42).fit(X_train_scaled, y_train)",
            "en": "Train Logistic Regression on scaled features with seed `42`.",
            "ar": "تدريب نموذج الانحدار اللوجستي على البيانات الموحّدة ببذرة 42.",
            "secret": "Wins here with `98.25%` accuracy and `98.12%` macro F1!"
          },
          {
            "line_no": 7,
            "code": "knn_param_grid = {'n_neighbors': [3, 5, 7, 9, 11], 'weights': ['uniform', 'distance']}",
            "en": "Define KNN search grid: 5 neighbor counts × 2 voting styles (`uniform` equal vote vs `distance` closer gets louder vote) = 10 combos.",
            "ar": "تحديد قيم بحث KNN: 5 أعداد جيران × طريقتي تصويت (متساوٍ أو حسب القرب) = 10 تركيبات.",
            "secret": "Odd values `[3,5,7,9,11]` help avoid tie votes in binary classification!"
          },
          {
            "line_no": 8,
            "code": "knn_grid = GridSearchCV(KNeighborsClassifier(), knn_param_grid, cv=5, scoring='accuracy')",
            "en": "Initialize 5-fold `GridSearchCV` optimizing accuracy for KNN.",
            "ar": "إعداد البحث الشبكي 5 طيّات لتعظيم الدقة لنموذج KNN.",
            "secret": "Note: subtle note — scaling was done before CV here; inside a Pipeline (like Project 1) is even stricter!"
          },
          {
            "line_no": 9,
            "code": "knn_grid.fit(X_train_scaled, y_train)",
            "en": "Run the KNN grid search on `X_train_scaled, y_train`.",
            "ar": "تشغيل بحث KNN على بيانات التدريب الموحّدة.",
            "secret": "Tests `10 × 5 = 50` fits."
          },
          {
            "line_no": 10,
            "code": "models['K-Neighbors (Tuned)'] = knn_grid.best_estimator_",
            "en": "Save the winning KNN classifier.",
            "ar": "حفظ أفضل نموذج KNN فائز.",
            "secret": "Winner: `n_neighbors=3`, `weights='uniform'`."
          },
          {
            "line_no": 11,
            "code": "print(f\"Best KNN Params: {knn_grid.best_params_}\")",
            "en": "Print the best KNN parameters found.",
            "ar": "طباعة أفضل إعدادات وجدت لنموذج KNN.",
            "secret": "Useful for verifying tuning."
          },
          {
            "line_no": 13,
            "code": "dt_param_grid = {'max_depth': [3, 5, 10, None], 'min_samples_split': [2, 5, 10]}",
            "en": "Define Decision Tree grid: 4 depths (`None` = unlimited) × 3 `min_samples_split` values = 12 combos.",
            "ar": "تحديد قيم بحث شجرة القرار: 4 أعماق × 3 حدود دنيا لتقسيم العقدة = 12 تركيبة.",
            "secret": "Controls how complex the tree is allowed to grow."
          },
          {
            "line_no": 14,
            "code": "dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=42), dt_param_grid, cv=5, scoring='accuracy')",
            "en": "Initialize 5-fold `GridSearchCV` for Decision Tree with seed `42`.",
            "ar": "إعداد البحث الشبكي 5 طيّات لشجرة القرار ببذرة 42.",
            "secret": "Tests `12 × 5 = 60` fits."
          },
          {
            "line_no": 15,
            "code": "dt_grid.fit(X_train_scaled, y_train)",
            "en": "Run the Decision Tree grid search on scaled training data.",
            "ar": "تشغيل بحث شجرة القرار على بيانات التدريب.",
            "secret": "Note: trees don't strictly need scaling, though it doesn't hurt them."
          },
          {
            "line_no": 16,
            "code": "models['Decision Tree (Tuned)'] = dt_grid.best_estimator_",
            "en": "Save the winning Decision Tree classifier.",
            "ar": "حفظ أفضل شجرة قرار فائزة.",
            "secret": "Winner: `max_depth=5`, `min_samples_split=5`."
          },
          {
            "line_no": 17,
            "code": "print(f\"Best Decision Tree Params: {dt_grid.best_params_}\")",
            "en": "Print the best Decision Tree parameters.",
            "ar": "طباعة أفضل إعدادات شجرة القرار.",
            "secret": "Prevents the tree from overfitting deeply."
          },
          {
            "line_no": 19,
            "code": "models['Random Forest'] = RandomForestClassifier(random_state=42).fit(X_train_scaled, y_train)",
            "en": "Train Random Forest with default `100` trees and seed `42`.",
            "ar": "تدريب الغابة العشوائية (100 شجرة افتراضياً) ببذرة 42.",
            "secret": "Gets `95.61%` accuracy here."
          },
          {
            "line_no": 21,
            "code": "models['Gradient Boosting'] = GradientBoostingClassifier(random_state=42).fit(X_train_scaled, y_train)",
            "en": "Train Gradient Boosting Classifier with seed `42`.",
            "ar": "تدريب نموذج التعزيز المتدرج للتصنيف ببذرة 42.",
            "secret": "Gets `95.61%` accuracy here."
          },
          {
            "line_no": 23,
            "code": "models['Support Vector Machine'] = SVC(probability=True, random_state=42).fit(X_train_scaled, y_train)",
            "en": "Train SVC with `probability=True` (enables `predict_proba`) and seed `42`.",
            "ar": "تدريب نموذج SVC مع تفعيل `probability=True` لحساب نسب الاحتمالات.",
            "secret": "Without `probability=True`, calling `predict_proba()` throws an error!"
          }
        ]
      },
      {
        "cell_index": 10,
        "title_en": "Cell 10 — Evaluating Accuracy, Precision, Recall & F1",
        "title_ar": "الخلية 10 — تقييم الدقة والاسترجاع وF1",
        "raw_code": "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score\n\nresults_list = []\n\nfor name, model in models.items():\n    y_pred = model.predict(X_test_scaled)\n\n    acc = accuracy_score(y_test, y_pred)\n    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)\n    rec = recall_score(y_test, y_pred, average='macro')\n    f1 = f1_score(y_test, y_pred, average='macro')\n\n    results_list.append({\n        'Model': name,\n        'Accuracy': acc,\n        'Precision (Macro)': prec,\n        'Recall (Macro)': rec,\n        'F1-score (Macro)': f1\n    })\n\nresults_df = pd.DataFrame(results_list).sort_values(by='F1-score (Macro)', ascending=False)\ndisplay(results_df)",
        "lines": [
          {
            "line_no": 1,
            "code": "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score",
            "en": "Import 4 classification metrics: Accuracy, Precision, Recall, and F1-score.",
            "ar": "استيراد مقاييس التصنيف الأربعة: الدقة، الدقة الإيجابية، الاسترجاع، وF1.",
            "secret": "Important in medicine: Accuracy alone can hide missed cancers!"
          },
          {
            "line_no": 3,
            "code": "results_list = []",
            "en": "Create empty list `results_list` to collect each model's metrics.",
            "ar": "إنشاء قائمة فارغة `results_list` لحفظ نتائج كل نموذج.",
            "secret": "Each dict becomes a row in `results_df`."
          },
          {
            "line_no": 5,
            "code": "for name, model in models.items():",
            "en": "Loop over all 7 trained models.",
            "ar": "المرور على كل النماذج السبعة المدربة.",
            "secret": "Evaluates every model on the exact same 114 unseen biopsies."
          },
          {
            "line_no": 6,
            "code": "    y_pred = model.predict(X_test_scaled)",
            "en": "Predict `0` or `1` for every biopsy in `X_test_scaled`.",
            "ar": "توقع 0 أو 1 لكل عينة في بيانات الاختبار `X_test_scaled`.",
            "secret": "Used to compute all 4 metrics."
          },
          {
            "line_no": 8,
            "code": "    acc = accuracy_score(y_test, y_pred)",
            "en": "Compute Accuracy = (correct guesses) / (total guesses).",
            "ar": "حساب الدقة الكلية = عدد التوقعات الصحيحة ÷ الإجمالي.",
            "secret": "Example: `112 / 114 = 98.25%`."
          },
          {
            "line_no": 9,
            "code": "    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)",
            "en": "Compute Macro Precision (average precision of class 0 and class 1); `zero_division=0` handles Dummy cleanly.",
            "ar": "حساب متوسط Precision للفئتين بالتساوي مع `zero_division=0` لتفادي تحذير القسمة على صفر.",
            "secret": "Answers: 'when the model predicts cancer, how often is it right?'"
          },
          {
            "line_no": 10,
            "code": "    rec = recall_score(y_test, y_pred, average='macro')",
            "en": "Compute Macro Recall (average recall of class 0 and class 1).",
            "ar": "حساب متوسط Recall للفئتين بالتساوي.",
            "secret": "Answers: 'of all real cancers, how many did the model catch?'"
          },
          {
            "line_no": 11,
            "code": "    f1 = f1_score(y_test, y_pred, average='macro')",
            "en": "Compute Macro F1-score (harmonic mean of Precision and Recall).",
            "ar": "حساب متوسط F1 (المتوسط التوافقي بين Precision وRecall).",
            "secret": "Balances false alarms against missed cancers!"
          },
          {
            "line_no": 13,
            "code": "    results_list.append({",
            "en": "Start appending this model's metric dict.",
            "ar": "بدء إضافة نتائج هذا النموذج إلى القائمة.",
            "secret": "Clean tabular structure."
          },
          {
            "line_no": 14,
            "code": "        'Model': name,",
            "en": "Save model name.",
            "ar": "حفظ اسم النموذج.",
            "secret": "Displayed as the first column."
          },
          {
            "line_no": 15,
            "code": "        'Accuracy': acc,",
            "en": "Save Accuracy.",
            "ar": "حفظ الدقة الكلية.",
            "secret": "Highest is `0.9825` (3-way tie: LR, SVC, KNN)."
          },
          {
            "line_no": 16,
            "code": "        'Precision (Macro)': prec,",
            "en": "Save Macro Precision.",
            "ar": "حفظ Precision.",
            "secret": "Weighted equally across both classes."
          },
          {
            "line_no": 17,
            "code": "        'Recall (Macro)': rec,",
            "en": "Save Macro Recall.",
            "ar": "حفظ Recall.",
            "secret": "Critical for cancer screening."
          },
          {
            "line_no": 18,
            "code": "        'F1-score (Macro)': f1",
            "en": "Save Macro F1-score.",
            "ar": "حفظ F1.",
            "secret": "Used as our tie-breaking ranking metric."
          },
          {
            "line_no": 19,
            "code": "    })",
            "en": "Close dict and `.append()`.",
            "ar": "إغلاق القاموس وإضافته للقائمة.",
            "secret": "Repeats 7 times."
          },
          {
            "line_no": 21,
            "code": "results_df = pd.DataFrame(results_list).sort_values(by='F1-score (Macro)', ascending=False)",
            "en": "Convert to DataFrame and sort highest F1-score first (`ascending=False`).",
            "ar": "تحويل القائمة إلى جدول وترتيبها تنازلياً حسب Macro F1 (الأعلى أولاً).",
            "secret": "Puts Logistic Regression right on top (row 0)."
          },
          {
            "line_no": 22,
            "code": "display(results_df)",
            "en": "Display the final leaderboard table.",
            "ar": "عرض جدول ترتيب النماذج النهائي.",
            "secret": "Replaced with `print(results_df.to_string(index=False))` in our `.py` script."
          }
        ]
      },
      {
        "cell_index": 11,
        "title_en": "Cell 11 — Confusion Matrix for the Best Model",
        "title_ar": "الخلية 11 — مصفوفة الالتباس لأفضل نموذج",
        "raw_code": "from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay\n\nbest_model_name = results_df.iloc[0]['Model']\nbest_model = models[best_model_name]\n\nprint(f\"Best model found: {best_model_name}\")\n\ny_pred_best = best_model.predict(X_test_scaled)\ncm = confusion_matrix(y_test, y_pred_best)\n\nplt.figure(figsize=(6, 5))\ndisplay_cm = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Malignant (0)', 'Benign (1)'])\ndisplay_cm.plot(cmap='Blues', ax=plt.gca())\nplt.title(f'Confusion Matrix - {best_model_name}')\nplt.show()",
        "lines": [
          {
            "line_no": 1,
            "code": "from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay",
            "en": "Import `confusion_matrix` and `ConfusionMatrixDisplay` for visual error breakdown.",
            "ar": "استيراد أدوات مصفوفة الالتباس لرؤية أنواع الأخطاء بصرياً.",
            "secret": "Shows True Positives, True Negatives, False Positives, and False Negatives!"
          },
          {
            "line_no": 3,
            "code": "best_model_name = results_df.iloc[0]['Model']",
            "en": "Grab the name of the #1 model at row `0` of `results_df`.",
            "ar": "استخراج اسم أفضل نموذج من الصف الأول في `results_df`.",
            "secret": "Here: `'Logistic Regression'`."
          },
          {
            "line_no": 4,
            "code": "best_model = models[best_model_name]",
            "en": "Fetch the fitted winning model object.",
            "ar": "استرجاع النموذج الفائز المدرب.",
            "secret": "Used to produce the confusion matrix."
          },
          {
            "line_no": 6,
            "code": "print(f\"Best model found: {best_model_name}\")",
            "en": "Print which model won.",
            "ar": "طباعة اسم النموذج الفائز.",
            "secret": "Shows `Best model found: Logistic Regression`."
          },
          {
            "line_no": 8,
            "code": "y_pred_best = best_model.predict(X_test_scaled)",
            "en": "Generate predictions for the 114 test biopsies using the best model.",
            "ar": "توليد توقعات أفضل نموذج على 114 عينة اختبار.",
            "secret": "Only 2 mistakes out of 114!"
          },
          {
            "line_no": 9,
            "code": "cm = confusion_matrix(y_test, y_pred_best)",
            "en": "Compute the 2×2 confusion matrix comparing `y_test` vs `y_pred_best`.",
            "ar": "حساب مصفوفة الالتباس 2×2 مقارنةً بالحقيقي والمتوقع.",
            "secret": "Diagonal = correct; off-diagonal = mistakes (false alarms vs missed cancers)."
          },
          {
            "line_no": 11,
            "code": "plt.figure(figsize=(6, 5))",
            "en": "Create a `6×5` inch figure.",
            "ar": "إنشاء شكل بحجم 6×5 بوصة.",
            "secret": "Clean compact square-ish plot."
          },
          {
            "line_no": 12,
            "code": "display_cm = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Malignant (0)', 'Benign (1)'])",
            "en": "Configure `ConfusionMatrixDisplay` with human-readable labels instead of bare `0` and `1`.",
            "ar": "إعداد عرض مصفوفة الالتباس بأسماء واضحة بدلاً من الأرقام المجردة 0 و1.",
            "secret": "`display_labels=['Malignant (0)', 'Benign (1)']` makes it unmistakable."
          },
          {
            "line_no": 13,
            "code": "display_cm.plot(cmap='Blues', ax=plt.gca())",
            "en": "Plot the matrix in `Blues` color scale onto the current matplotlib axes (`plt.gca()`).",
            "ar": "رسم المصفوفة بتدرج اللون الأزرق على المحور الحالي.",
            "secret": "Darker blue = larger number of biopsies in that box."
          },
          {
            "line_no": 14,
            "code": "plt.title(f'Confusion Matrix - {best_model_name}')",
            "en": "Set title with the winning model's name.",
            "ar": "إضافة عنوان يوضح اسم النموذج الفائز.",
            "secret": "Clearly identifies which model produced the matrix."
          },
          {
            "line_no": 15,
            "code": "plt.show()",
            "en": "Display the confusion matrix.",
            "ar": "عرض مصفوفة الالتباس.",
            "secret": "Always inspect which corner holds the errors!"
          }
        ]
      }
    ]
  },
  {
    "id": "project3",
    "badge": "Project 3 · Image Classification",
    "title_en": "Sign Language Digits Recognition",
    "title_ar": "التعرّف على أرقام لغة الإشارة (صور)",
    "subtitle_en": "Every single line of project3_images.ipynb explained in simple English & Arabic — plus every number and hidden detail.",
    "subtitle_ar": "شرح كل سطر من ملف project3_images.ipynb بالإنجليزية والعربية البسيطة مع توضيح كل رقم وكل سر تقني.",
    "problem_en": "We have hand-sign photos representing digits 0 through 9. We convert each photo to grayscale ('L'), shrink it to 32×32 pixels (= 1,024 numbers per image), normalize pixel values to 0–1, and train classifiers to recognize which digit is signed.",
    "problem_ar": "لدينا صور لإشارات اليد تمثل الأرقام من 0 إلى 9. نحوّل كل صورة إلى أبيض وأسود ('L') ونصغرها إلى 32×32 بكسل (= 1024 رقماً لكل صورة)، ونوحّد قيم البكسل بين 0 و1، ثم ندرّب نماذج لتحديد الرقم.",
    "pdf_name": "Project3_Images_Explanation.pdf",
    "key_numbers": [
      [
        "[:150]",
        "Limits each digit folder to 150 images (10 × 150 = 1,500 images total) for faster training.",
        "يأخذ أول 150 صورة من كل رقم (10 × 150 = 1,500 صورة) لتسريع التدريب."
      ],
      [
        "(32, 32)",
        "Resizes every photo to 32×32 grayscale = 1,024 features per image.",
        "يصغّر كل صورة إلى 32×32 أبيض وأسود = 1,024 قيمة لكل صورة."
      ],
      [
        "/ 255.0",
        "Scales 8-bit pixel values (0=black..255=white) down to 0.0–1.0.",
        "يقسم قيم البكسل (0 إلى 255) لتصبح بين 0.0 و1.0."
      ],
      [
        "max_iter=500",
        "Gives LogisticRegression up to 500 steps to converge (default 100 often stops early on 1,024 features!).",
        "يعطي الانحدار اللوجستي حتى 500 خطوة ليتقارب (الافتراضي 100 لا يكفي غالباً لـ 1024 ميزة)."
      ],
      [
        "cv=3",
        "3-fold cross-validation on SVC grid (faster than 5-fold on 1,024-pixel images).",
        "تحقق متقاطع 3 طيّات لنموذج SVC ليكون أسرع من 5 مع صور 1024 بكسل."
      ],
      [
        "C=[1, 10]",
        "Controls SVC margin stiffness; C=10 wins here with 82.0% accuracy across 10 classes!",
        "يتحكم بقوة معاقبة الأخطاء في SVC؛ فاز C=10 بدقة 82.0% عبر 10 أرقام!"
      ]
    ],
    "cells": [
      {
        "cell_index": 1,
        "title_en": "Cell 1 — Importing Libraries",
        "title_ar": "الخلية 1 — استيراد المكتبات",
        "raw_code": "import os\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport pandas as pd\nfrom PIL import Image\nfrom sklearn.model_selection import train_test_split, GridSearchCV\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.ensemble import RandomForestClassifier\nfrom sklearn.svm import SVC\nfrom sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay",
        "lines": [
          {
            "line_no": 1,
            "code": "import os",
            "en": "Import `os` to list folders/files and build cross-platform file paths.",
            "ar": "استيراد `os` لاستعراض المجلدات والملفات وبناء المسارات.",
            "secret": "Essential for reading images organized into class subfolders `0/`..`9/`."
          },
          {
            "line_no": 2,
            "code": "import numpy as np",
            "en": "Import numpy (`np`) for image arrays, reshaping, and random sampling.",
            "ar": "استيراد numpy للتعامل مع مصفوفات الصور وتغيير أبعادها والاختيار العشوائي.",
            "secret": "An image is just a 2D grid of numbers in NumPy!"
          },
          {
            "line_no": 3,
            "code": "import matplotlib.pyplot as plt",
            "en": "Import matplotlib.pyplot (`plt`) to display hand images, bar charts, and matrices.",
            "ar": "استيراد matplotlib.pyplot لعرض الصور والمخططات البيانية.",
            "secret": "`imshow(..., cmap='gray')` renders 2D arrays as black-and-white pictures."
          },
          {
            "line_no": 4,
            "code": "import pandas as pd",
            "en": "Import pandas (`pd`) to show the final metrics table cleanly.",
            "ar": "استيراد pandas لعرض جدول المقارنة النهائي بشكل مرتب.",
            "secret": "Turns the metrics list into a neat DataFrame."
          },
          {
            "line_no": 5,
            "code": "from PIL import Image",
            "en": "Import `Image` from Pillow (`PIL`) to open, grayscale, and resize JPG photos.",
            "ar": "استيراد `Image` من مكتبة Pillow لفتح الصور وتحويلها وتغيير حجمها.",
            "secret": "Note: package install name is `Pillow`, import name is `PIL`!"
          },
          {
            "line_no": 6,
            "code": "from sklearn.model_selection import train_test_split, GridSearchCV",
            "en": "Import `train_test_split` and `GridSearchCV` for splitting and SVC tuning.",
            "ar": "استيراد أدوات تقسيم البيانات والبحث عن أفضل إعدادات لـ SVC.",
            "secret": "Uses `stratify=y` so all 10 digits appear equally in test."
          },
          {
            "line_no": 7,
            "code": "from sklearn.preprocessing import StandardScaler",
            "en": "Import `StandardScaler` to standardize every pixel position across all images.",
            "ar": "استيراد `StandardScaler` لتوحيد مقياس كل موقع بكسل عبر جميع الصور.",
            "secret": "Helps SVM and Logistic Regression converge faster and more accurately."
          },
          {
            "line_no": 8,
            "code": "from sklearn.linear_model import LogisticRegression",
            "en": "Import `LogisticRegression` — a fast linear multiclass baseline.",
            "ar": "استيراد `LogisticRegression` كنموذج خطي سريع متعدد الفئات.",
            "secret": "Learns 10 linear templates (one per digit)."
          },
          {
            "line_no": 9,
            "code": "from sklearn.ensemble import RandomForestClassifier",
            "en": "Import `RandomForestClassifier` — ensemble of decision trees over pixel values.",
            "ar": "استيراد `RandomForestClassifier` (غابة عشوائية من الأشجار).",
            "secret": "Learns pixel-comparison rules; achieves `75.0%` here."
          },
          {
            "line_no": 10,
            "code": "from sklearn.svm import SVC",
            "en": "Import `SVC` (Support Vector Classifier) — usually strongest classical ML model on small image sets!",
            "ar": "استيراد `SVC` الذي غالباً يكون الأقوى بين النماذج الكلاسيكية للصور الصغيرة.",
            "secret": "Wins Project 3 decisively with `82.0%` accuracy!"
          },
          {
            "line_no": 11,
            "code": "from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay",
            "en": "Import accuracy, macro precision/recall/F1, and confusion matrix tools.",
            "ar": "استيراد مقاييس الدقة وPrecision وRecall وF1 ومصفوفة الالتباس.",
            "secret": "`precision_recall_fscore_support` calculates all 3 scores in ONE call!"
          }
        ]
      },
      {
        "cell_index": 2,
        "title_en": "Cell 2 — Downloading Dataset in Colab",
        "title_ar": "الخلية 2 — تحميل الصور في Colab",
        "raw_code": "!git clone https://github.com/ardamavi/Sign-Language-Digits-Dataset.git\n!ls Sign-Language-Digits-Dataset",
        "lines": [
          {
            "line_no": 1,
            "code": "!git clone https://github.com/ardamavi/Sign-Language-Digits-Dataset.git",
            "en": "Colab shell command (`!`): clone the public GitHub Sign Language Digits dataset into Colab.",
            "ar": "أمر طرفية في Colab (علامة `!`): تحميل مستودع صور لغة الإشارة من GitHub.",
            "secret": "Shell magic `!` ONLY works in Colab/Jupyter — in our `.py` script we use your already-downloaded local folder!"
          },
          {
            "line_no": 2,
            "code": "!ls Sign-Language-Digits-Dataset",
            "en": "Colab shell command (`!`): list files inside the cloned folder to verify download worked.",
            "ar": "أمر طرفية لعرض محتويات المجلد والتأكد من اكتمال التحميل.",
            "secret": "Pure sanity check inside Colab."
          }
        ]
      },
      {
        "cell_index": 3,
        "title_en": "Cell 3 — Loading, Grayscaling & Resizing Images",
        "title_ar": "الخلية 3 — تحميل الصور وتحويلها وتصغيرها",
        "raw_code": "dataset_path = 'Sign-Language-Digits-Dataset/Dataset'\nclasses = sorted(os.listdir(dataset_path))\n\nX, y = [], []\nfor class_name in classes:\n    class_dir = os.path.join(dataset_path, class_name)\n    if os.path.isdir(class_dir):\n        for img_name in os.listdir(class_dir)[:150]: # limit to 150 images per class for speed\n            img_path = os.path.join(class_dir, img_name)\n            try:\n                img = Image.open(img_path).convert('L').resize((32, 32))\n                X.append(np.array(img))\n                y.append(int(class_name))\n            except:\n                pass\n\nX, y = np.array(X), np.array(y)\nprint(f\"Dataset Loaded! Images: {X.shape}, Labels: {y.shape}\")",
        "lines": [
          {
            "line_no": 1,
            "code": "dataset_path = 'Sign-Language-Digits-Dataset/Dataset'",
            "en": "Set folder path containing the 10 class subfolders (`0` through `9`).",
            "ar": "تحديد مسار المجلد الذي يحتوي على 10 مجلدات فرعية للأرقام من 0 إلى 9.",
            "secret": "Locally mapped to `Project 3/data/ardamavi Sign-Language-Digits-Dataset master Dataset`."
          },
          {
            "line_no": 2,
            "code": "classes = sorted(os.listdir(dataset_path))",
            "en": "List and alphabetically sort folder names (`['0','1',...,'9']`).",
            "ar": "قراءة أسماء المجلدات وترتيبها لتصبح `['0','1',...,'9']`.",
            "secret": "Secret: in our `.py` script we also filter `os.path.isdir(...)` so stray files can't break labels!"
          },
          {
            "line_no": 4,
            "code": "X, y = [], []",
            "en": "Create empty Python lists `X` (for images) and `y` (for numeric labels).",
            "ar": "إنشاء قائمتين فارغتين: `X` للصور و`y` للأرقام الصحيحة (التسميات).",
            "secret": "Converted to NumPy arrays right after the loop."
          },
          {
            "line_no": 5,
            "code": "for class_name in classes:",
            "en": "Loop over each digit class name (`'0'`, `'1'`, ..., `'9'`).",
            "ar": "المرور على كل مجلد رقم من 0 إلى 9.",
            "secret": "Folder name IS the label!"
          },
          {
            "line_no": 6,
            "code": "    class_dir = os.path.join(dataset_path, class_name)",
            "en": "Build full path to that digit's subfolder (`dataset_path/class_name`).",
            "ar": "بناء المسار الكامل لمجلد الرقم الحالي.",
            "secret": "`os.path.join` safely handles `/` on Linux and `\\` on Windows."
          },
          {
            "line_no": 7,
            "code": "    if os.path.isdir(class_dir):",
            "en": "Verify it's actually a directory (skip any stray files like `README.md`).",
            "ar": "التأكد أن العنصر مجلد فعلاً (وليس ملفاً جانبياً).",
            "secret": "Defensive programming!"
          },
          {
            "line_no": 8,
            "code": "        for img_name in os.listdir(class_dir)[:150]: # limit to 150 images per class for speed",
            "en": "Loop over ONLY the first `150` images in that digit folder for speed (`150 × 10 = 1,500` total).",
            "ar": "أخذ أول 150 صورة فقط من كل رقم لتسريع التدريب (المجموع 1500 صورة).",
            "secret": "Full dataset has ~2,062 images — you can pass `--max-per-class 0` in our script/app to use ALL of them!"
          },
          {
            "line_no": 9,
            "code": "            img_path = os.path.join(class_dir, img_name)",
            "en": "Build full path to the individual JPG image file.",
            "ar": "بناء المسار الكامل لملف الصورة.",
            "secret": "Example: `.../0/IMG_1118.JPG`."
          },
          {
            "line_no": 10,
            "code": "            try:",
            "en": "Start a `try:` block so one corrupted image won't crash the entire loop.",
            "ar": "بدء كتلة `try:` حتى لا تتوقف العملية بسبب صورة واحدة تالفة.",
            "secret": "Handy safeguard when loading thousands of files."
          },
          {
            "line_no": 11,
            "code": "                img = Image.open(img_path).convert('L').resize((32, 32))",
            "en": "Open image, convert to grayscale (`'L'` = 1 channel luminance, drops RGB's 3x bloat!), and resize to `32×32` pixels.",
            "ar": "فتح الصورة وتحويلها إلى أبيض وأسود (`'L'`) وتصغيرها إلى `32×32` بكسل لتقليل الحجم والزمن.",
            "secret": "Big secret: 100×100 RGB = 30,000 numbers/image; 32×32 grayscale = just 1,024 numbers (30× smaller!)."
          },
          {
            "line_no": 12,
            "code": "                X.append(np.array(img))",
            "en": "Convert the PIL image to a `32×32` NumPy matrix and append it to `X`.",
            "ar": "تحويل الصورة إلى مصفوفة NumPy بحجم 32×32 وإضافتها إلى `X`.",
            "secret": "Pixel values are integers from `0` (pure black) to `255` (pure white)."
          },
          {
            "line_no": 13,
            "code": "                y.append(int(class_name))",
            "en": "Convert folder name string (e.g. `'5'`) to integer (`5`) and append to `y`.",
            "ar": "تحويل اسم المجلد النصي (مثل `'5'`) إلى رقم صحيح (`5`) وإضافته إلى `y`.",
            "secret": "Classifiers expect numeric targets."
          },
          {
            "line_no": 14,
            "code": "            except:",
            "en": "Catch any error reading a bad file.",
            "ar": "التقاط أي خطأ قد يحدث عند قراءة ملف تالف.",
            "secret": "In our `.py` script we use `except Exception:` (cleaner than bare `except:`)."
          },
          {
            "line_no": 15,
            "code": "                pass",
            "en": "Silently skip the unreadable file and continue loading the rest.",
            "ar": "تخطي الملف التالف وإكمال تحميل باقي الصور.",
            "secret": "Keeps the loader running smoothly."
          },
          {
            "line_no": 17,
            "code": "X, y = np.array(X), np.array(y)",
            "en": "Convert Python lists into fast NumPy arrays: `X.shape = (1500, 32, 32)` and `y.shape = (1500,)`.",
            "ar": "تحويل القوائم إلى مصفوفات NumPy سريعة بأبعاد `(1500, 32, 32)` و`(1500,)`.",
            "secret": "3D tensor: `(num_images, height, width)`."
          },
          {
            "line_no": 18,
            "code": "print(f\"Dataset Loaded! Images: {X.shape}, Labels: {y.shape}\")",
            "en": "Print confirmation showing exact image array shape and label count.",
            "ar": "طباعة رسالة تأكيد تعرض أبعاد الصور وعدد التسميات.",
            "secret": "Output: `Images: (1500, 32, 32), Labels: (1500,)`."
          }
        ]
      },
      {
        "cell_index": 5,
        "title_en": "Cell 5 — Visualizing Sample Digits & Class Counts",
        "title_ar": "الخلية 5 — عرض عينات الأرقام وتوزيع الفئات",
        "raw_code": "fig, axes = plt.subplots(1, 10, figsize=(12, 2))\nfor i in range(10):\n    idx = np.where(y == i)[0][0]\n    axes[i].imshow(X[idx], cmap='gray')\n    axes[i].set_title(f\"C: {y[idx]}\")\n    axes[i].axis('off')\nplt.show()\n\nunique, counts = np.unique(y, return_counts=True)\nplt.figure(figsize=(6, 2))\nplt.bar(unique, counts, color='gray')\nplt.title(\"Samples per Class\")\nplt.xticks(unique)\nplt.show()",
        "lines": [
          {
            "line_no": 1,
            "code": "fig, axes = plt.subplots(1, 10, figsize=(12, 2))",
            "en": "Create a wide strip of `10` side-by-side image slots (`12×2` inches).",
            "ar": "إنشاء صف من 10 صور متجاورة (واحدة لكل رقم من 0 إلى 9).",
            "secret": "Quick visual check that labels match the real hand signs!"
          },
          {
            "line_no": 2,
            "code": "for i in range(10):",
            "en": "Loop `i` from `0` to `9`.",
            "ar": "المرور من الرقم 0 إلى الرقم 9.",
            "secret": "One example per class."
          },
          {
            "line_no": 3,
            "code": "    idx = np.where(y == i)[0][0]",
            "en": "Find the index of the VERY FIRST image whose label equals `i`.",
            "ar": "إيجاد موقع أول صورة تحمل الرقم `i`.",
            "secret": "`np.where(y == i)[0][0]` grabs the first matching index."
          },
          {
            "line_no": 4,
            "code": "    axes[i].imshow(X[idx], cmap='gray')",
            "en": "Render that `32×32` image in grayscale (`cmap='gray'`).",
            "ar": "عرض الصورة بحجم 32×32 بتدرج الرمادي.",
            "secret": "Without `cmap='gray'`, matplotlib uses green/yellow (`viridis`) colors!"
          },
          {
            "line_no": 5,
            "code": "    axes[i].set_title(f\"C: {y[idx]}\")",
            "en": "Put the digit label above each hand image (`C: 0`, `C: 1`, ...).",
            "ar": "كتابة اسم الفئة فوق كل صورة.",
            "secret": "Confirms `'0'` really shows a zero sign, etc."
          },
          {
            "line_no": 6,
            "code": "    axes[i].axis('off')",
            "en": "Hide pixel coordinate axes/ticks around the image for a clean gallery look.",
            "ar": "إخفاء أرقام المحاور حول الصورة ليبدو العرض أنظف.",
            "secret": "Standard practice when displaying photos."
          },
          {
            "line_no": 7,
            "code": "plt.show()",
            "en": "Display the 10-digit preview strip.",
            "ar": "عرض شريط معاينة الأرقام العشرة.",
            "secret": "Always inspect your actual images before training!"
          },
          {
            "line_no": 9,
            "code": "unique, counts = np.unique(y, return_counts=True)",
            "en": "Count how many images exist for each unique digit (`150` each).",
            "ar": "حساب عدد الصور الموجودة لكل رقم (150 صورة لكل رقم).",
            "secret": "Confirms our dataset is perfectly balanced across all 10 digits."
          },
          {
            "line_no": 10,
            "code": "plt.figure(figsize=(6, 2))",
            "en": "Create a compact bar chart figure (`6×2` inches).",
            "ar": "إنشاء شكل صغير للأعمدة بحجم 6×2 بوصة.",
            "secret": "Clean visual balance check."
          },
          {
            "line_no": 11,
            "code": "plt.bar(unique, counts, color='gray')",
            "en": "Plot a gray bar chart of sample counts per class.",
            "ar": "رسم أعمدة رمادية توضح عدد الصور لكل رقم.",
            "secret": "All bars have the same height = balanced!"
          },
          {
            "line_no": 12,
            "code": "plt.title(\"Samples per Class\")",
            "en": "Title the bar chart.",
            "ar": "إضافة عنوان للمخطط.",
            "secret": "Labels the chart clearly."
          },
          {
            "line_no": 13,
            "code": "plt.xticks(unique)",
            "en": "Show ticks for all 10 digits (`0`–`9`) on the x-axis.",
            "ar": "عرض كل الأرقام من 0 إلى 9 على المحور الأفقي.",
            "secret": "Ensures none of the tick numbers get skipped automatically."
          },
          {
            "line_no": 14,
            "code": "plt.show()",
            "en": "Display the class balance bar chart.",
            "ar": "عرض مخطط توازن الفئات.",
            "secret": "Balanced classes make Accuracy a trustworthy metric!"
          }
        ]
      },
      {
        "cell_index": 6,
        "title_en": "Cell 6 — Flattening, Normalizing, Splitting & Scaling",
        "title_ar": "الخلية 6 — فرد الصور والتطبيع والتقسيم والتوحيد",
        "raw_code": "X_flat = X.reshape(X.shape[0], -1) / 255.0\n\nX_train, X_test, y_train, y_test = train_test_split(\n    X_flat, y, test_size=0.2, stratify=y, random_state=42\n)\n\nscaler = StandardScaler()\nX_train_scaled = scaler.fit_transform(X_train)\nX_test_scaled = scaler.transform(X_test)",
        "lines": [
          {
            "line_no": 1,
            "code": "X_flat = X.reshape(X.shape[0], -1) / 255.0",
            "en": "Flatten every `32×32` 2D image into a `1,024`-long 1D vector (`-1` means 'calculate automatically'), and divide by `255.0` to scale pixels from `0–255` into `0.0–1.0`.",
            "ar": "فرد كل صورة 32×32 إلى صف واحد من 1024 رقماً (`-1` يحسب الطول تلقائياً)، ثم القسمة على `255.0` لتصبح القيم بين 0 و1.",
            "secret": "Classic ML models (LR, RF, SVC) need flat 2D tables `(samples, features)` — unlike CNNs!"
          },
          {
            "line_no": 3,
            "code": "X_train, X_test, y_train, y_test = train_test_split(",
            "en": "Call `train_test_split` to divide flattened images.",
            "ar": "بدء تقسيم الصور المفرودة إلى تدريب واختبار.",
            "secret": "Creates `1,200` training images and `300` test images."
          },
          {
            "line_no": 4,
            "code": "    X_flat, y, test_size=0.2, stratify=y, random_state=42",
            "en": "Use 80% train / 20% test, `stratify=y` (30 test photos per digit!), and fixed seed `42`.",
            "ar": "استخدام 80% تدريب و20% اختبار، مع `stratify=y` (30 صورة اختبار لكل رقم!) وبذرة 42.",
            "secret": "`stratify=y` prevents one digit from having too few test photos."
          },
          {
            "line_no": 5,
            "code": ")",
            "en": "Close the `train_test_split` call.",
            "ar": "إغلاق دالة تقسيم البيانات.",
            "secret": "Guarantees exact same 300 test photos every run."
          },
          {
            "line_no": 7,
            "code": "scaler = StandardScaler()",
            "en": "Create a `StandardScaler` object.",
            "ar": "إنشاء كائن `StandardScaler` لتوحيد مقياس البكسلات.",
            "secret": "Gives every pixel coordinate mean=0, std=1."
          },
          {
            "line_no": 8,
            "code": "X_train_scaled = scaler.fit_transform(X_train)",
            "en": "Fit scaler on `X_train` ONLY and transform it.",
            "ar": "تعلّم المقياس من التدريب فقط وتحويل `X_train`.",
            "secret": "Prevents leaking test pixel brightness stats into training."
          },
          {
            "line_no": 9,
            "code": "X_test_scaled = scaler.transform(X_test)",
            "en": "Transform `X_test` using the training scaler.",
            "ar": "تحويل `X_test` بنفس مقياس التدريب.",
            "secret": "Ready for honest evaluation."
          }
        ]
      },
      {
        "cell_index": 8,
        "title_en": "Cell 8 — Training Models & Tuning SVC",
        "title_ar": "الخلية 8 — تدريب النماذج وضبط SVC",
        "raw_code": "models = {\n    'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),\n    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)\n}\n\npredictions = {}\nfor name, clf in models.items():\n    clf.fit(X_train_scaled, y_train)\n    predictions[name] = clf.predict(X_test_scaled)\n\nsvc_param_grid = {'C': [1, 10], 'gamma': ['scale']}\nsvc_grid = GridSearchCV(SVC(kernel='rbf', random_state=42), svc_param_grid, cv=3)\nsvc_grid.fit(X_train_scaled, y_train)\n\nprint(\"Best SVC Parameters:\", svc_grid.best_params_)\npredictions['SVC (Tuned)'] = svc_grid.best_estimator_.predict(X_test_scaled)",
        "lines": [
          {
            "line_no": 1,
            "code": "models = {",
            "en": "Start dictionary `models` with the two untuned models.",
            "ar": "بدء قاموس `models` بالنموذجين الأولين.",
            "secret": "SVC is tuned right afterward."
          },
          {
            "line_no": 2,
            "code": "    'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),",
            "en": "Logistic Regression with `max_iter=500` (default `100` often warns it didn't finish converging on 1,024 features!) and seed `42`.",
            "ar": "الانحدار اللوجستي مع `max_iter=500` (لأن الافتراضي 100 لا يكفي غالباً مع 1024 ميزة!) وبذرة 42.",
            "secret": "Reaches `68.67%` accuracy across 10 digits (random guessing = only 10%!)."
          },
          {
            "line_no": 3,
            "code": "    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)",
            "en": "Random Forest with `100` trees and fixed seed `42`.",
            "ar": "الغابة العشوائية بـ 100 شجرة وبذرة 42.",
            "secret": "Reaches `75.00%` accuracy."
          },
          {
            "line_no": 4,
            "code": "}",
            "en": "Close the `models` dictionary.",
            "ar": "إغلاق قاموس النماذج.",
            "secret": "Two fast baselines ready."
          },
          {
            "line_no": 6,
            "code": "predictions = {}",
            "en": "Create empty dict `predictions` to store each model's predicted digits on `X_test`.",
            "ar": "إنشاء قاموس فارغ `predictions` لحفظ توقعات كل نموذج.",
            "secret": "Saves predictions for metrics, confusion matrix, and previews."
          },
          {
            "line_no": 7,
            "code": "for name, clf in models.items():",
            "en": "Loop over Logistic Regression and Random Forest.",
            "ar": "المرور على الانحدار اللوجستي والغابة العشوائية.",
            "secret": "Trains both sequentially."
          },
          {
            "line_no": 8,
            "code": "    clf.fit(X_train_scaled, y_train)",
            "en": "Fit classifier on the `1,200` scaled training images.",
            "ar": "تدريب النموذج على 1200 صورة تدريب موحّدة.",
            "secret": "Fast on CPU."
          },
          {
            "line_no": 9,
            "code": "    predictions[name] = clf.predict(X_test_scaled)",
            "en": "Predict digits for the `300` unseen test images and store them.",
            "ar": "توقع الأرقام لـ 300 صورة اختبار وحفظها.",
            "secret": "Each array holds 300 integers from 0 to 9."
          },
          {
            "line_no": 11,
            "code": "svc_param_grid = {'C': [1, 10], 'gamma': ['scale']}",
            "en": "Define SVC search grid: `C` = `[1, 10]` (regularization strength) and `gamma='scale'` (smart RBF kernel width).",
            "ar": "تحديد بحث SVC: معامل العقوبة `C` بقيمتي 1 و10 مع `gamma='scale'`.",
            "secret": "Small grid (`2 × 3 folds = 6 fits`) keeps training snappy on 1,024 pixels."
          },
          {
            "line_no": 12,
            "code": "svc_grid = GridSearchCV(SVC(kernel='rbf', random_state=42), svc_param_grid, cv=3)",
            "en": "Create 3-fold `GridSearchCV` using RBF kernel SVC (`kernel='rbf'` learns smooth curved boundaries!).",
            "ar": "إعداد بحث شبكي 3 طيّات لنموذج SVC بنواة RBF التي تتعلم حدوداً منحنية.",
            "secret": "Why `cv=3` instead of `cv=5`? Faster training on high-dimensional image arrays!"
          },
          {
            "line_no": 13,
            "code": "svc_grid.fit(X_train_scaled, y_train)",
            "en": "Run SVC grid search on `X_train_scaled, y_train`.",
            "ar": "تشغيل بحث SVC على بيانات التدريب الموحّدة.",
            "secret": "Tests `C=1` and `C=10`, then refits the winner on all 1,200 training images."
          },
          {
            "line_no": 15,
            "code": "print(\"Best SVC Parameters:\", svc_grid.best_params_)",
            "en": "Print winning SVC parameters.",
            "ar": "طباعة أفضل إعدادات وجدت لـ SVC.",
            "secret": "Winner here: `{'C': 10, 'gamma': 'scale'}`!"
          },
          {
            "line_no": 16,
            "code": "predictions['SVC (Tuned)'] = svc_grid.best_estimator_.predict(X_test_scaled)",
            "en": "Predict the 300 test images using the winning tuned SVC model.",
            "ar": "توقع 300 صورة اختبار باستخدام أفضل نموذج SVC.",
            "secret": "Hits `82.00%` accuracy!"
          }
        ]
      },
      {
        "cell_index": 10,
        "title_en": "Cell 10 — Comparing Model Metrics",
        "title_ar": "الخلية 10 — مقارنة مقاييس النماذج",
        "raw_code": "metrics = []\nfor name, preds in predictions.items():\n    acc = accuracy_score(y_test, preds)\n    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='macro')\n    metrics.append([name, acc, prec, rec, f1])\n\ndf_metrics = pd.DataFrame(metrics, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'])\ndisplay(df_metrics)",
        "lines": [
          {
            "line_no": 1,
            "code": "metrics = []",
            "en": "Create an empty list `metrics` to hold one summary row per model.",
            "ar": "إنشاء قائمة فارغة `metrics` لجمع صف النتائج لكل نموذج.",
            "secret": "Will become a clean comparison DataFrame."
          },
          {
            "line_no": 2,
            "code": "for name, preds in predictions.items():",
            "en": "Loop over all 3 models' test predictions (`Logistic Regression`, `Random Forest`, `SVC (Tuned)`).",
            "ar": "المرور على توقعات النماذج الثلاثة.",
            "secret": "Evaluates every model on the exact same 300 test images."
          },
          {
            "line_no": 3,
            "code": "    acc = accuracy_score(y_test, preds)",
            "en": "Compute overall Accuracy across all 10 digit classes.",
            "ar": "حساب الدقة الكلية عبر جميع الأرقام العشرة.",
            "secret": "Random guess = `10%`; SVC = `82.0%`!"
          },
          {
            "line_no": 4,
            "code": "    prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average='macro')",
            "en": "Compute Macro Precision, Recall, and F1 all in one call (ignoring the 4th item `support` via `_`).",
            "ar": "حساب Precision وRecall وF1 دفعة واحدة (وتجاهل العنصر الرابع باستخدام `_`).",
            "secret": "Python convention: `_` means 'we don't need this return value'."
          },
          {
            "line_no": 5,
            "code": "    metrics.append([name, acc, prec, rec, f1])",
            "en": "Append `[name, acc, prec, rec, f1]` row to `metrics`.",
            "ar": "إضافة صف نتائج النموذج الحالي إلى القائمة.",
            "secret": "Five columns total."
          },
          {
            "line_no": 7,
            "code": "df_metrics = pd.DataFrame(metrics, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score'])",
            "en": "Build `df_metrics` DataFrame with clear column names.",
            "ar": "إنشاء جدول `df_metrics` بعناوين واضحة للأعمدة.",
            "secret": "Easy to scan side by side."
          },
          {
            "line_no": 8,
            "code": "display(df_metrics)",
            "en": "Display the metrics table cleanly in Colab/Jupyter.",
            "ar": "عرض جدول المقارنة بشكل مرتب.",
            "secret": "In `.py` script we use `print(df_metrics.to_string(index=False))`."
          }
        ]
      },
      {
        "cell_index": 11,
        "title_en": "Cell 11 — SVC Confusion Matrix (10×10)",
        "title_ar": "الخلية 11 — مصفوفة الالتباس (10×10)",
        "raw_code": "cm = confusion_matrix(y_test, predictions['SVC (Tuned)'])\nConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap='Blues')\nplt.title(\"SVC Confusion Matrix\")\nplt.show()",
        "lines": [
          {
            "line_no": 1,
            "code": "cm = confusion_matrix(y_test, predictions['SVC (Tuned)'])",
            "en": "Compute the `10×10` confusion matrix comparing true digits vs tuned SVC predictions.",
            "ar": "حساب مصفوفة الالتباس 10×10 مقارنةً بالأرقام الحقيقية وتوقعات SVC.",
            "secret": "Shows EXACTLY which digits get confused (e.g., `7` vs `8` or `6` vs `8`)!"
          },
          {
            "line_no": 2,
            "code": "ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap='Blues')",
            "en": "Plot the `10×10` confusion matrix labeled `0`–`9` in `Blues`.",
            "ar": "رسم مصفوفة الالتباس بتسميات الأرقام من 0 إلى 9 وبألوان زرقاء.",
            "secret": "Strong dark diagonal = model nails most digits!"
          },
          {
            "line_no": 3,
            "code": "plt.title(\"SVC Confusion Matrix\")",
            "en": "Add chart title `SVC Confusion Matrix`.",
            "ar": "إضافة عنوان المخطط.",
            "secret": "Clearly identifies the model."
          },
          {
            "line_no": 4,
            "code": "plt.show()",
            "en": "Display the confusion matrix.",
            "ar": "عرض مصفوفة الالتباس.",
            "secret": "Helpful for spotting visually similar hand signs."
          }
        ]
      },
      {
        "cell_index": 12,
        "title_en": "Cell 12 — Spot-Checking 5 Random Test Predictions",
        "title_ar": "الخلية 12 — فحص 5 توقعات عشوائية بصرياً",
        "raw_code": "fig, axes = plt.subplots(1, 5, figsize=(10, 2))\nfor i in range(5):\n    idx = np.random.randint(0, len(y_test))\n    axes[i].imshow(X_test[idx].reshape(32, 32), cmap='gray')\n    true_lbl, pred_lbl = y_test[idx], predictions['SVC (Tuned)'][idx]\n    color = 'green' if true_lbl == pred_lbl else 'red'\n    axes[i].set_title(f\"T: {true_lbl} | P: {pred_lbl}\", color=color)\n    axes[i].axis('off')\nplt.show()",
        "lines": [
          {
            "line_no": 1,
            "code": "fig, axes = plt.subplots(1, 5, figsize=(10, 2))",
            "en": "Create a horizontal strip of `5` side-by-side image slots (`10×2` inches).",
            "ar": "إنشاء شريط عرض لـ 5 صور اختبار متجاورة.",
            "secret": "Visual spot-check makes model behavior concrete!"
          },
          {
            "line_no": 2,
            "code": "for i in range(5):",
            "en": "Loop 5 times to display 5 random test images.",
            "ar": "تكرار الحلقة 5 مرات لعرض 5 صور اختبار عشوائية.",
            "secret": "Changes every time you re-run the cell."
          },
          {
            "line_no": 3,
            "code": "    idx = np.random.randint(0, len(y_test))",
            "en": "Pick a random test image index between `0` and `len(y_test)-1` (`299`).",
            "ar": "اختيار رقم صورة عشوائي من بيانات الاختبار (من 0 إلى 299).",
            "secret": "Note: `randint` can occasionally pick the same index twice; our app uses `choice(..., replace=False)`."
          },
          {
            "line_no": 4,
            "code": "    axes[i].imshow(X_test[idx].reshape(32, 32), cmap='gray')",
            "en": "Reshape the flat `1,024`-number row back into a `32×32` image and draw it in grayscale.",
            "ar": "إعادة تشكيل الصف المفرود (1024) إلى صورة 32×32 وعرضها بالرمادي.",
            "secret": "Uses unscaled `X_test` (`0..1`), NOT `X_test_scaled`, so the photo looks natural!"
          },
          {
            "line_no": 5,
            "code": "    true_lbl, pred_lbl = y_test[idx], predictions['SVC (Tuned)'][idx]",
            "en": "Grab both the true digit (`T`) and SVC's predicted digit (`P`).",
            "ar": "استخراج الرقم الحقيقي والرقم الذي توقعه نموذج SVC.",
            "secret": "Used to color-code the title."
          },
          {
            "line_no": 6,
            "code": "    color = 'green' if true_lbl == pred_lbl else 'red'",
            "en": "Set title color to green if correct, red if wrong.",
            "ar": "جعل لون العنوان أخضر إذا كان التوقع صحيحاً وأحمر إذا كان خاطئاً.",
            "secret": "Instant visual feedback!"
          },
          {
            "line_no": 7,
            "code": "    axes[i].set_title(f\"T: {true_lbl} | P: {pred_lbl}\", color=color)",
            "en": "Display title like `T: 5 | P: 5` in green or red.",
            "ar": "عرض العنوان مثل `T: 5 | P: 5` باللون المناسب.",
            "secret": "Shows True vs Predicted right over each hand photo."
          },
          {
            "line_no": 8,
            "code": "    axes[i].axis('off')",
            "en": "Hide axis ticks/borders for a crisp gallery look.",
            "ar": "إخفاء المحاور والحدود لمظهر أنيق.",
            "secret": "Cleaner image tiles."
          },
          {
            "line_no": 9,
            "code": "plt.show()",
            "en": "Display the 5 random spot-check predictions.",
            "ar": "عرض الصور الخمس مع نتائج التوقع.",
            "secret": "Fun way to see what trips up a simple 32×32 grayscale classifier!"
          }
        ]
      }
    ]
  }
];
