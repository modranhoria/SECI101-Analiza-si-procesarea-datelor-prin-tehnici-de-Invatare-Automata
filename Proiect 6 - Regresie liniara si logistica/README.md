# Proiect 6 – Regresie Liniară și Regresie Logistică

## Obiectivul laboratorului

Acest proiect prezintă două metode importante de învățare automată:

1. **Regresia liniară** – utilizată pentru estimarea unei valori numerice. Sunt abordate regresia liniară simplă și regresia liniară multiplă, folosind date despre cheltuielile de publicitate și vânzări.
2. **Regresia logistică** – utilizată pentru clasificare. În exemplul laboratorului, modelul identifică specia unei flori din setul de date **Iris**, pe baza caracteristicilor măsurate.

Cele două părți folosesc seturi de date diferite și urmăresc obiective diferite: regresia liniară estimează o valoare continuă (`Sales`), în timp ce regresia logistică prezice o clasă (`setosa`, `versicolor` sau `virginica`).

---

# Partea I – Regresie liniară

## 1. Importarea bibliotecilor și a setului de date

Pentru manipularea și analiza datelor sunt utilizate Pandas și NumPy, iar pentru reprezentări grafice sunt folosite Matplotlib și Seaborn.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

Setul de date este citit din fișierul `advertising.csv`:

```python
dataset = pd.read_csv("advertising.csv")
dataset.head()
```

Fișierul trebuie să se afle în același director cu notebook-ul sau trebuie indicată calea corectă către acesta. Setul utilizat în exemplu conține 200 de observații și patru coloane:

- `TV` – bugetul investit în publicitate TV;
- `Radio` – bugetul investit în publicitate radio;
- `Newspaper` – bugetul investit în publicitate în ziare;
- `Sales` – vânzările obținute, variabila țintă.

Scopul este construirea unui model care estimează `Sales` pe baza bugetului alocat uneia sau mai multor platforme de publicitate.

## 2. Analiza Exploratorie a datelor (EDA)

Înainte de antrenarea modelului este verificată structura setului de date și calitatea valorilor.

### 2.1. Dimensiunea setului de date

```python
dataset.shape
```

Rezultatul indică numărul de observații și numărul de coloane. În setul de date utilizat în laborator, dimensiunea este de 200 de observații și 4 caracteristici.

### 2.2. Verificarea valorilor lipsă

```python
dataset.isna().sum()
```

Metoda `isna()` identifică valorile lipsă, iar `sum()` numără valorile lipsă din fiecare coloană.

### 2.3. Verificarea duplicatelor

```python
dataset.duplicated().any()
```

Instrucțiunea verifică dacă există cel puțin un rând duplicat.

### 2.4. Statistici descriptive

```python
dataset.describe()
```

`describe()` afișează statistici descriptive pentru coloanele numerice, precum numărul de valori, media, abaterea standard, valorile minime și maxime și quartilele.

### 2.5. Distribuția variabilei țintă

```python
sns.histplot(dataset["Sales"], bins=5)
plt.xlabel("Sales")
plt.title("Distribuția vânzărilor")
plt.show()
```

Histograma oferă o imagine asupra distribuției valorilor `Sales`. În materialul laboratorului, distribuția este descrisă ca fiind aproximativ normală.

### 2.6. Relația dintre variabilele de intrare și vânzări

```python
sns.pairplot(
    dataset,
    x_vars=["TV", "Radio", "Newspaper"],
    y_vars="Sales",
    kind="scatter"
)
plt.show()
```

Diagramele de dispersie permit observarea relației dintre fiecare canal de publicitate și vânzări. În exemplul analizat, `TV` prezintă o relație pozitivă și aproximativ liniară cu `Sales`, în timp ce relația pentru `Newspaper` pare mai slabă.

### 2.7. Matricea de corelație

```python
sns.heatmap(dataset.corr(), annot=True)
plt.title("Matricea de corelație")
plt.show()
```

Matricea de corelație sintetizează relația liniară dintre variabile. Un coeficient apropiat de `1` indică o corelație pozitivă puternică, unul apropiat de `-1` indică o corelație negativă puternică, iar o valoare apropiată de `0` indică o corelație liniară slabă.

În exemplul din material, `TV` este caracteristica cel mai puternic corelată cu `Sales` (aproximativ `0.9`).

## 3. Regresie liniară simplă

Regresia liniară simplă estimează o variabilă numerică țintă folosind o singură caracteristică de intrare. În primul experiment, vânzările sunt estimate pe baza bugetului de publicitate TV.

Modelul are forma:

$$
Y = \beta_0 + \beta_1 X + e
$$

unde:

- `Y` – variabila dependentă sau țintă (`Sales`);
- `X` – variabila independentă (`TV`);
- `β0` – interceptul, adică valoarea estimată a lui `Y` atunci când `X = 0`;
- `β1` – coeficientul de regresie sau panta dreptei;
- `e` – componenta de eroare.

### 3.1. Definirea caracteristicii și a variabilei țintă

```python
X = dataset[["TV"]]
y = dataset["Sales"]
```

`X` conține caracteristica utilizată pentru predicție, iar `y` conține valorile reale ale vânzărilor. Se folosesc paranteze pătrate duble pentru ca `X` să rămână un DataFrame cu o singură coloană.

### 3.2. Împărțirea datelor în seturi de antrenare și testare

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25
)
```

Setul de antrenare este folosit pentru determinarea coeficienților modelului, iar setul de testare pentru evaluarea predicțiilor pe observații care nu au fost folosite la antrenare. `test_size=0.25` alocă 25% dintre observații pentru testare.

### 3.3. Definirea și antrenarea modelului

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
```

`LinearRegression()` creează modelul de regresie liniară, iar `fit()` determină coeficienții care minimizează suma pătratelor reziduurilor pe setul de antrenare.

### 3.4. Afișarea coeficienților și a ecuației

```python
a = model.intercept_
print("a =", a)

b = model.coef_
print("b =", b)
```

`intercept_` returnează termenul liber `β0`, iar `coef_` returnează panta `β1`. Ecuația estimată are forma:

$$
\widehat{Sales} = \beta_0 + \beta_1 \cdot TV
$$

### 3.5. Reprezentarea grafică a liniei de regresie

```python
y_estimated = model.predict(X)

plt.scatter(X, y, color="blue", label="Puncte")
plt.plot(X, y_estimated, color="red", label="Linia de regresie")

plt.xlabel("TV")
plt.ylabel("Sales")
plt.title("Regresie liniară simplă")
plt.legend()
plt.show()
```

Punctele albastre reprezintă observațiile din setul de date, iar linia roșie reprezintă valorile estimate de model. Graficul ilustrează relația liniară învățată între bugetul TV și vânzări.

### 3.6. Predicții și evaluarea modelului

Predicțiile pentru setul de testare sunt obținute cu `predict()`:

```python
y_pred = model.predict(X_test)
```

Pentru evaluarea regresiei sunt utilizate MAE, MSE, RMSE și coeficientul de determinare `R²`.

```python
from sklearn import metrics

mae = metrics.mean_absolute_error(y_test, y_pred)
print("Mean absolute error:", mae)

mse = metrics.mean_squared_error(y_test, y_pred)
print("Mean squared error:", mse)

rmse = metrics.root_mean_squared_error(y_test, y_pred)
print("Root mean squared error:", rmse)

r2 = model.score(X, y)
print("Coeficient de determinare R2:", r2)
```

Interpretarea metricilor:

- **MAE (Mean Absolute Error)** – media valorilor absolute ale diferențelor dintre valorile reale și cele estimate. Este exprimată în aceeași unitate ca variabila țintă.
- **MSE (Mean Squared Error)** – media pătratelor erorilor. Penalizează mai puternic erorile mari și este exprimată în unități pătrate.
- **RMSE (Root Mean Squared Error)** – rădăcina pătrată a MSE. Este exprimată în aceeași unitate ca `Sales` și oferă o măsură a mărimii tipice a erorii.
- **R² (coeficientul de determinare)** – indică proporția variației variabilei țintă explicată de model. O valoare mai apropiată de `1` indică o potrivire mai bună.

Dacă versiunea instalată de Scikit-learn nu include `root_mean_squared_error`, RMSE poate fi calculat echivalent folosind:

```python
rmse = np.sqrt(mse)
```

## 4. Regresie liniară multiplă

Regresia liniară multiplă extinde modelul simplu și utilizează două sau mai multe caracteristici pentru estimarea aceleiași variabile țintă. În acest laborator sunt folosite toate cele trei canale de publicitate: `TV`, `Radio` și `Newspaper`.

Modelul este descris de relația:

$$
Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \ldots + \beta_n X_n + e
$$

Pentru setul `Advertising`, ecuația are forma:

$$
\widehat{Sales} = \beta_0 + \beta_1 TV + \beta_2 Radio + \beta_3 Newspaper
$$

Fiecare coeficient exprimă modificarea estimată a vânzărilor la creșterea cu o unitate a caracteristicii corespunzătoare, menținând constante celelalte caracteristici.

### 4.1. Definirea caracteristicilor și a variabilei țintă

```python
X = dataset[["TV", "Radio", "Newspaper"]]
y = dataset["Sales"]
```

### 4.2. Împărțirea datelor

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25
)
```

Se păstrează 25% din observații pentru testare și 75% pentru antrenare.

### 4.3. Antrenarea modelului

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

### 4.4. Afișarea coeficienților

```python
print("Intercept:", model.intercept_)
print("Coeficienți:", model.coef_)
```

Coeficienții sunt afișați în ordinea caracteristicilor din `X`: `TV`, `Radio`, `Newspaper`. Semnul pozitiv indică o asociere pozitivă cu predicția, iar semnul negativ indică o asociere negativă, ținând constante celelalte caracteristici.

Pentru a asocia explicit fiecare coeficient cu numele caracteristicii:

```python
for feature, coefficient in zip(X.columns, model.coef_):
    print(feature, "->", coefficient)
```

### 4.5. Predicții și compararea valorilor reale cu cele estimate

```python
y_pred = model.predict(X_test)

comparison = pd.DataFrame({
    "Valoare reală": y_test,
    "Valoare prezisă": y_pred
})
print(comparison.head())
```

Tabelul permite compararea valorilor reale din `y_test` cu predicțiile corespunzătoare din `y_pred`.

### 4.6. Predicția pentru o valoare nouă

Modelul poate fi utilizat pentru estimarea vânzărilor unei campanii pentru care sunt cunoscute bugetele celor trei canale:

```python
new_campaign = pd.DataFrame({
    "TV": [56],
    "Radio": [55],
    "Newspaper": [67]
})

new_prediction = model.predict(new_campaign)
print("Vânzări estimate:", new_prediction[0])
```

Valorile introduse trebuie să fie exprimate în aceleași unități și să respecte ordinea/numele caracteristicilor utilizate la antrenare.

### 4.7. Evaluarea modelului multiplu

```python
mae = metrics.mean_absolute_error(y_test, y_pred)
print("Mean absolute error:", mae)

mse = metrics.mean_squared_error(y_test, y_pred)
print("Mean squared error:", mse)

rmse = np.sqrt(mse)
print("Root mean squared error:", rmse)

r2 = model.score(X, y)
print("Coeficient de determinare R2:", r2)
```

Se folosesc aceleași metrici ca la regresia simplă, pentru a putea compara cele două abordări. Un model multiplu poate utiliza informația din mai multe variabile predictive, dar performanța sa trebuie evaluată pe date de testare, nu doar pe datele folosite la antrenare.

---

# Partea a II-a – Regresie logistică

## 1. Obiectiv și setul de date Iris

Regresia logistică este utilizată pentru **clasificare**, chiar dacă termenul „regresie” apare în denumirea algoritmului. În acest exemplu, modelul clasifică florile Iris în una dintre cele trei specii:

- `setosa`;
- `versicolor`;
- `virginica`.

Setul de date Iris este încărcat din colecția inclusă în Scikit-learn, fără a fi necesar un fișier CSV separat.

### 1.1. Importarea bibliotecilor

```python
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
```

### 1.2. Încărcarea setului de date

```python
dataset = datasets.load_iris(as_frame=True)
```

Setul Iris conține 150 de observații, patru caracteristici numerice și trei clase.

### 1.3. Explorarea caracteristicilor și a claselor

```python
print("Caracteristici:", dataset.feature_names)
print("Clase:", dataset.target_names)
```

Cele patru caracteristici sunt lungimea și lățimea sepalului, respectiv lungimea și lățimea petalei.

## 2. Împărțirea datelor în seturi de antrenare și testare

```python
X = dataset.data
y = dataset.target
```

- `X` este matricea caracteristicilor, cu patru coloane numerice;
- `y` este vectorul etichetelor, codificate numeric pentru cele trei specii.

Dimensiunea și statisticile caracteristicilor pot fi analizate astfel:

```python
print(X.shape)
X.describe()
```

Dimensiunea vectorului țintă:

```python
print(y.shape)
```

Pentru fiecare observație din `X` există o etichetă corespunzătoare în `y`.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25
)
```

Setul de antrenare este utilizat pentru învățarea parametrilor modelului, iar setul de testare pentru verificarea capacității de clasificare pe observații neutilizate la antrenare.

Dimensiunile celor patru subseturi pot fi verificate astfel:

```python
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
```

## 3. Definirea și antrenarea modelului de regresie logistică

```python
model = LogisticRegression()
model.fit(X_train, y_train)
```

`LogisticRegression` învață o relație liniară între caracteristici și scorurile asociate claselor. În problema cu trei specii, modelul estimează clasa corespunzătoare fiecărei observații.

Regresia logistică folosește o funcție logistică pentru clasificarea binară și o extensie pentru clasificarea multiclasă.

## 4. Afișarea coeficienților și a termenilor liberi

```python
print("a =", model.intercept_)
print("b =", model.coef_)
```

În clasificarea multiclasă, `coef_` conține câte un set de coeficienți pentru fiecare clasă, iar `intercept_` conține termenii liberi corespunzători.

Pentru modelul Iris, ordinea claselor este cea din `dataset.target_names`: `setosa`, `versicolor`, `virginica`. Fiecare coeficient este asociat uneia dintre cele patru caracteristici.

### Interpretarea coeficienților

Coeficienții oferă informații despre modul în care caracteristicile influențează scorul asociat unei clase:

- un coeficient pozitiv indică faptul că o valoare mai mare a caracteristicii contribuie la creșterea scorului clasei respective;
- un coeficient negativ indică o contribuție în sens opus;
- semnul și magnitudinea coeficienților trebuie interpretate împreună cu celelalte caracteristici și cu modelul multiclasă.

Lungimea și lățimea petalei contribuie în mod important la separarea claselor, în timp ce contribuția caracteristicilor sepalului diferă între clase.

## 5. Predicții și evaluarea modelului

### 5.1. Determinarea predicțiilor

```python
y_pred = model.predict(X_test)
```

`predict()` returnează clasa prezisă pentru fiecare observație din setul de testare.

### 5.2. Matricea de confuzie

Matricea de confuzie compară clasele reale cu cele prezise și arată numărul observațiilor clasificate corect sau confundate cu alte clase.

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=dataset.target_names,
    yticklabels=dataset.target_names
)
plt.xlabel("Clasa prezisă")
plt.ylabel("Clasa reală")
plt.title("Matricea de confuzie – Iris")
plt.show()
```

### 5.3. Acuratețe și classification report

```python
from sklearn.metrics import accuracy_score, classification_report

accuracy = accuracy_score(y_test, y_pred)
print("Acuratețe:", accuracy)

print(classification_report(
    y_test,
    y_pred,
    target_names=dataset.target_names
))
```

Metricile afișate în raport sunt:

- **Precision** – proporția predicțiilor unei clase care sunt corecte;
- **Recall** – proporția observațiilor reale ale unei clase identificate corect;
- **F1-score** – media armonică dintre precision și recall;
- **Support** – numărul de observații reale din fiecare clasă în setul evaluat.

Acuratețea reprezintă proporția totală a observațiilor clasificate corect. Raportul pe clase este util pentru a identifica dacă modelul se comportă diferit pentru `setosa`, `versicolor` și `virginica`.

---

# Observații privind rularea și reproductibilitatea

1. **Fișierul `advertising.csv` este necesar pentru Partea I.** Acesta trebuie să fie disponibil în directorul din care este rulat `Regresie_liniara.ipynb` în Google Colab. Notebook-ul se așteaptă la coloanele `TV`, `Radio`, `Newspaper` și `Sales`.
2. **Setul Iris este inclus în Scikit-learn.** Pentru Partea a II-a nu este necesar un fișier de date separat.
3. **Împărțirile din notebook nu fixează `random_state`.** Prin urmare, valorile coeficienților și metricile pot varia de la o rulare la alta. Pentru rezultate reproductibile se poate adăuga, de exemplu, `random_state=42` în `train_test_split()`.
4. În cazul în care apare o eroare pentru `metrics.root_mean_squared_error`, se poate utiliza `np.sqrt(mse)` pentru calculul RMSE.

# Fișiere necesare

- `README.md` – explicațiile și exemplele de cod pentru laborator;
- `Regresie_liniara.ipynb` – notebook-ul pentru regresia liniară simplă și multiplă;
- `Regresie_logistica.ipynb` – notebook-ul pentru clasificarea Iris folosind regresia logistică;
- `advertising.csv` – setul de date necesar pentru Partea I;