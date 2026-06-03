 # =============================================================================
# ENCABEZADO
# =============================================================================

# Nombre del grupo: JPG
# Participantes: Gaspar Urrutia, Julieta Valdez, Pedro Vicente
# Incluye funciones, análisis, visualizaciones y modelos utilizados
# en la exploración del dataset Fashion-MNIST, con el fin de desarrollar
# modelos de clasificación binaria y multiclase.

#%% imports

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, KFold
#%% lectura documento
df = pd.read_csv('Fashion-MNIST.csv')
#%% funciones
def devolver_imgs(df): #función para observar las imágenes 
    return df.iloc[:,1:-1].values.reshape((-1,28,28))

def testear_modelo_knn(k_list, X_train, y_train, X_test, y_test, title):
    k_acc = []
    for k in k_list:
        modelo = KNeighborsClassifier(n_neighbors = k)
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        k_acc.append(accuracy_score(y_test, y_pred))
        
    plt.plot(k_list, k_acc)
    plt.xlabel('k')
    plt.ylabel('accuracy score')
    plt.title(title)
    plt.show()
    
    return k_acc

def evaluar_arboles(X, y, alturas, criterio):
    kf = KFold(n_splits=5) #5 folds 
    resultados = np.zeros((5, len(alturas)))

    for i, (train_index, test_index) in enumerate(kf.split(X)):
        kf_X_train, kf_X_test = X.iloc[train_index], X.iloc[test_index]
        kf_y_train, kf_y_test = y.iloc[train_index], y.iloc[test_index]
    
        for j, h in enumerate(alturas):
            arbol = tree.DecisionTreeClassifier(max_depth=h, criterion=criterio)
            arbol.fit(kf_X_train, kf_y_train)
            pred = arbol.predict(kf_X_test)
            resultados[i, j] = accuracy_score(kf_y_test, pred)

    return resultados, resultados.mean(axis=0)
#%% procesamiento
df_img = df.iloc[:,1:-1].values.reshape((-1,28,28))  #array con cada imagen en (28,28)
labels = {0:'remera', 1:'pantalon', 2:'buzo', 3:'vestido', 4:'campera', 5:'zapato abierto', 6:'camisa', 7:'zapatilla',
          8:'bolso', 9:'bota'} #dict con los labels y el tipo de ropa que representan


#%% ploteamos un par de imágenes con sus labels para el análisis
for i in range(40):
    plt.imshow(devolver_imgs(df)[i], cmap='gray')
    plt.title(labels[int(df.iloc[i,-1])])
    plt.show()

#%% analizamos la varianza de los pixels y graficamos
pixeles_x_var = df.iloc[:, 1:-1].var(axis=0)

plt.imshow(np.array(pixeles_x_var).reshape((28,28)))
plt.title('Pixeles según su varianza')
plt.plot()
#%% prendas promedio
prendas_promedio_lista = []

for i in range(10): 
    prendas_promedio_lista.append(df.loc[df['label']==i, 'pixel0':'pixel783'].mean(axis=0))

prendas_promedio = pd.DataFrame(prendas_promedio_lista) #df con una fila por clase representando sus promedios 
prendas_promedio['tipo_prenda'] = [labels[i] for i in range(10)]
#%% imagen de todas las clases promedio
for i in range(10):
    plt.imshow(np.array(prendas_promedio.iloc[i, :-1]).astype('float64').reshape((28,28)), cmap='gray')
    plt.title(list(labels.values())[i] + " promedio")
    plt.show()

#%% matriz de distancias entre prendas
distancias_lista = []

for i in range(10):
    fila = []
    for j in range(10):
        fila.append(np.linalg.norm(prendas_promedio.iloc[j, :-1] - prendas_promedio.iloc[i, :-1]))
        
    distancias_lista.append(fila)
    
distancias = np.array(distancias_lista)
    
for fila in distancias.round():
    print(fila)
#%%
# =============================================================================
#  CLASIFICACIÓN BINARIA
# =============================================================================

#%% diferencia entre bolsos y remeras
bolsos_remeras = df.loc[(df['label']==0) | (df['label']==8)]
cant_remeras = len(bolsos_remeras[bolsos_remeras['label']==0].values)
cant_bolsos = len(bolsos_remeras[bolsos_remeras['label']==8].values)

X_train, X_test, y_train, y_test = train_test_split(bolsos_remeras.iloc[:, 1:-1], bolsos_remeras.iloc[:,-1], test_size=0.1, random_state=12)
#%% pixeles según varianza entre todas las clases
pixeles_x_var.sort_values()

#agarramos los pixeles con más varianza cuando miramos todo el dataset (3 atributos)
X_train_var_3 = X_train.loc[:, ['pixel43', 'pixel40', 'pixel41']]
X_test_var_3 = X_test.loc[:, ['pixel43', 'pixel40', 'pixel41']]
#%% 
k_list = [2,3,5,10,15,20,25,30,50,70,100,200]

k_acc = testear_modelo_knn(k_list, X_train_var_3, y_train, X_test_var_3, 
                           y_test, "Exactitud según k con los 3 pixeles de mayor varianza")

for i, k in enumerate(k_list): 
    print("k: ", k, "acc: ", k_acc[i]) 
    
# Veo que la mayor exactitud está alrededor de los 30
#%%
k_fino = np.arange(30,45) #para algunos k hicimos la prueba con k fino simplemente para hallar el valor de k exacto para su mayor exactitud

k_acc = testear_modelo_knn(k_fino, X_train_var_3, y_train, X_test_var_3, 
                           y_test, "Exactitud según k con los 3 pixeles de mayor varianza")

for i, k in enumerate(k_fino):
    print("k: ", k, "acc: ", k_acc[i])

# el k ideal es 39 para estos tres pixeles
#%% agarramos los pixeles con más varianza cuando miramos todo el dataset (5 atributos)
X_train_var_5 = X_train.loc[:, ['pixel43', 'pixel40', 'pixel41','pixel42','pixel44']]
X_test_var_5 = X_test.loc[:, ['pixel43', 'pixel40', 'pixel41','pixel42','pixel44']]
#%%
k_acc = testear_modelo_knn(k_list, X_train_var_5, y_train, X_test_var_5, 
                           y_test, "Exactitud según k con los 5 pixeles de mayor varianza")

for i, k in enumerate(k_list): 
    print("k: ", k, "acc: ", k_acc[i]) 
    
# Veo que la mayor exactitud está entre 5 y 10
#%%
k_fino = np.arange(5,10) 

k_acc = testear_modelo_knn(k_fino, X_train_var_5, y_train, X_test_var_5, 
                           y_test, "Exactitud según k con los 5 pixeles de mayor varianza")

for i, k in enumerate(k_fino):
    print("k: ", k, "acc: ", k_acc[i])

# el k ideal es 9 para estos pixeles
#%% pixeles según varianza entre todas las clases 2
# PERO tomando pixels que no estén juntos (3 atributos)
pixeles_x_var.sort_values()

#agarramos los pixeles con más varianza cuando miramos todo el dataset
X_train_var2_3 = X_train.loc[:, ['pixel43', 'pixel40', 'pixel740']]
X_test_var2_3 = X_test.loc[:, ['pixel43', 'pixel40', 'pixel740']]
#%% 
k_acc = testear_modelo_knn(k_list, X_train_var2_3, y_train, X_test_var2_3,
                           y_test, "Exactitud según k con 3 pixeles de mayor varianza de zonas separadas")

for i, k in enumerate(k_list): 
    print("k: ", k, "acc: ", k_acc[i]) 
# es peor que los anteriores

#%% pixeles según varianza entre todas las clases 2
# PERO tomando pixels que no estén juntos (5 atributos)
pixeles_x_var.sort_values()

#agarramos los pixeles con más varianza cuando miramos todo el dataset
X_train_var2_5 = X_train.loc[:, ['pixel43', 'pixel40', 'pixel740','pixel70','pixel287']]
X_test_var2_5 = X_test.loc[:, ['pixel43', 'pixel40', 'pixel740','pixel70','pixel287']]
#%% 
k_acc = testear_modelo_knn(k_list, X_train_var2_5, y_train, X_test_var2_5, y_test,
                           "Exactitud según k con 5 pixeles de mayor varianza de zonas separadas")

# Dio bastante mejor! 
# Vamos a ver cuál es el mejor k
for i, k in enumerate(k_list):
    print("k: ", k, "acc: ", k_acc[i])  
# el mejor está entre 5 y 10

#%%
k_fino = np.arange(4, 10)

k_acc = k_acc = testear_modelo_knn(k_fino, X_train_var2_5, y_train, X_test_var2_5, y_test,
                                   "Exactitud según k con 5 pixeles de zonas separadas")

for k, acc in zip(k_fino, k_acc):
    print(k, acc)
# el mejor es 5
#%% pixeles según la varianza entre bolsos y remeras(3 atributos)
var_bolsos_remeras = bolsos_remeras.var(axis=0)
bolsos_remeras.std(axis=0).sort_values()

X_train_var3_3 = X_train.loc[:, ['pixel744', 'pixel743','pixel745']]
X_test_var3_3 = X_test.loc[:, ['pixel744', 'pixel743','pixel745']]
#%% 
k_acc = testear_modelo_knn(k_list, X_train_var3_3, y_train, X_test_var3_3, y_test, 
                           "Exactitud con 3 pixeles más variados entre bolsos y remeras")

# Vamos a ver cuál es el mejor k
for i, k in enumerate(k_list):
    print("k: ", k, "acc: ", k_acc[i])  

# Es mucho peor.
#%% pixeles según la varianza entre bolsos y remeras (5 atributos)
X_train_var3_5 = X_train.loc[:, ['pixel744', 'pixel743','pixel745','pixel742','pixel741']]
X_test_var3_5 = X_test.loc[:, ['pixel744', 'pixel743','pixel745','pixel742','pixel741']]
#%%
k_acc = testear_modelo_knn(k_list, X_train_var3_5, y_train, X_test_var3_5, y_test, 
                   "Exactitud con 5 pixeles más variados entre bolsos y remeras")

for i, k in enumerate(k_list):
    print("k: ", k, "acc: ", k_acc[i])  
# Sigue siendo peor
#%% calculo para el criterio de la diferencia absoluta
suma_remeras = df.loc[df['label']==0, 'pixel0':'pixel783'].sum()
suma_bolsos = df.loc[df['label']==8, 'pixel0':'pixel783'].sum()

diff = suma_remeras - suma_bolsos
abs_diff = abs(diff)

plt.imshow(np.array(diff).reshape((28,28)))
plt.title('Diferencia entre los bolsos y las remeras')
plt.savefig('diff bolsos remeras')
plt.plot()

plt.show()

plt.imshow(np.array(abs_diff).reshape((28,28)))
plt.title('Valor absoluto de la diferencia entre los bolsos y las remeras')
plt.savefig('abs diff bolsos remeras')
plt.plot()
#%% pixeles según el valor absoluto de la diferencia entre bolsos y remeras (3 atributos)
X_train_abs_3 = X_train.loc[:, ['pixel554', 'pixel526', 'pixel538']]
X_test_abs_3 = X_test.loc[:, ['pixel554', 'pixel526', 'pixel538']]
#%% 
k_acc = testear_modelo_knn(k_list, X_train_abs_3, y_train, X_test_abs_3, y_test, 
                   "Exactitud con 3 pixeles según valor abs. de la dif. entre bolsos y remeras")

for i, k in enumerate(k_list):
    print("k: ", k, "acc: ", k_acc[i])  
#Buenos resultados, mejores hasta ahora
#%%
k_fino = np.arange(20,30)

k_acc = testear_modelo_knn(k_fino, X_train_abs_3, y_train, X_test_abs_3, y_test, 
                   "Exactitud con 3 pixeles según valor abs. de la dif. entre bolsos y remeras")

for i, k in enumerate(k_fino):
    print("k: ", k, "acc: ", k_acc[i]) 
#%% pixeles según el valor absoluto de la diferencia entre bolsos y remeras (5 atributos)
X_train_abs_5 = X_train.loc[:, ['pixel554', 'pixel526', 'pixel538','pixel582','pixel498']]
X_test_abs_5 = X_test.loc[:, ['pixel554', 'pixel526', 'pixel538','pixel582','pixel498']]
#%% 
k_acc = testear_modelo_knn(k_list, X_train_abs_5, y_train, X_test_abs_5, y_test, 
                   "Exactitud con 5 pixeles según valor abs. de la dif. entre bolsos y remeras")

for i, k in enumerate(k_list):
    print("k: ", k, "acc: ", k_acc[i])  

#%% pixeles según el valor absoluto de la diferencia entre bolsos y remeras distribución (3 atributos)
X_train_abs2_3 = X_train.loc[:, ['pixel71', 'pixel554', 'pixel538']]
X_test_abs2_3 = X_test.loc[:, ['pixel71', 'pixel554', 'pixel538']]
#%% 
k_acc = testear_modelo_knn(k_list, X_train_abs2_3, y_train, X_test_abs2_3, y_test, 
                   "Exactitud con 3 pixeles según valor abs. de la dif. entre bolsos y remeras distribuidos")

for i, k in enumerate(k_list):
    print("k: ", k, "acc: ", k_acc[i])  
#Aún mejor
#%% pixeles según el valor absoluto de la diferencia entre bolsos y remeras distribución (5 atributos)
X_train_abs2_5 = X_train.loc[:, ['pixel71', 'pixel554', 'pixel538','pixel39','pixel482']]
X_test_abs2_5 = X_test.loc[:, ['pixel71', 'pixel554', 'pixel538','pixel39','pixel482']]
#%% 
k_acc = testear_modelo_knn(k_list, X_train_abs2_5, y_train, X_test_abs2_5, y_test, 
                   "Exactitud con 5 pixeles según valor abs. de la dif. entre bolsos y remeras distribuidos")

for i, k in enumerate(k_list):
    print("k: ", k, "acc: ", k_acc[i])  
#%% prueba del anterior pero con 14 atributos
X_train_abs2_14 = X_train.loc[:, ['pixel554', 'pixel526', 'pixel538','pixel39','pixel482','pixel470','pixel610','pixel414','pixel70','pixel45','pixel98','pixel75','pixel91','pixel498']]
X_test_abs2_14 = X_test.loc[:, ['pixel554', 'pixel526', 'pixel538','pixel39','pixel482','pixel470','pixel610','pixel414','pixel70','pixel45','pixel98','pixel75','pixel91','pixel498']]
#%%
k_acc = testear_modelo_knn(k_list, X_train_abs2_14, y_train, X_test_abs2_14, y_test, 
                   "Exactitud con 14 pixeles según valor abs. de la dif. entre bolsos y remeras distribuidos")

for i, k in enumerate(k_list):
    print("k: ", k, "acc: ", k_acc[i])   
#%% prueba para analizar sobreajuste
top_200_pixeles = pixeles_x_var.sort_values(ascending=False).head(200)

X_train_abs2_200 = X_train.loc[:, top_200_pixeles.index]
X_test_abs2_200 = X_test.loc[:, top_200_pixeles.index]
#%%
k_acc = testear_modelo_knn(k_list, X_train_abs2_200, y_train, X_test_abs2_200, y_test, 
                   "Evaluación de sobreajuste con 200 pixeles")

for i, k in enumerate(k_list):
    print("k: ", k, "acc: ", k_acc[i])  
    
# no se observa sobreajuste
#%% evaluación de matriz de confusión para el mejor modelo con 3 atributos (abs diff con pixeles dispersos)

modelo = KNeighborsClassifier(n_neighbors = 21)
modelo.fit(X_train_abs2_3, y_train)
y_pred = modelo.predict(X_test_abs2_3)
y_test_array = np.array(y_test)
confusion = confusion_matrix(y_test, y_pred)
confusion_img = ConfusionMatrixDisplay(confusion_matrix=confusion,
                              display_labels=[0,8])

confusion_img.plot()
plt.show()
#%%
# =============================================================================
# CLASIFICACIÓN MULTICLASE
# =============================================================================
#%% held out
X_dev, X_eval, y_dev, y_eval = train_test_split(df.iloc[:, 1:-1], df.iloc[:, -1], test_size=0.1, random_state=14)
#%% arboles de decisión
X_train, X_test, y_train, y_test = train_test_split(X_dev, y_dev, test_size=0.1, random_state=14)
arbol = tree.DecisionTreeClassifier(criterion="entropy", max_depth=4)
arbol = arbol.fit(X_train, y_train)
#%% plot de arbol de profundidad 4
plt.figure(figsize=[100,15])
tree.plot_tree(arbol, feature_names = X_dev.columns.tolist(), class_names = [labels[i] for i in range(10)],filled = True, rounded = True, fontsize = 10)
#%% exploración árbol h = 4
# Nodo 0 (raíz)
print("Nodo: 0")
print("El atributo utilizado es el pixel:", arbol.tree_.feature[0]) # Este es el pixel decisivo en el primer corte
print("Con corte:", arbol.tree_.threshold[0]) # Este el umbral
#%%
hijo_izq = arbol.tree_.children_left[0] # Nodo 1
hijo_der = arbol.tree_.children_right[0] # Nodo 16

# Vemos que en el hijo izquierdo más importantes son 
# la 5, 7 y 9 (zapatos) y en menor medida la 8 (bolsos)
print("Muestras por clase en el hijo izquierdo\n", (arbol.tree_.value[hijo_izq] * arbol.tree_.n_node_samples[hijo_izq]).astype('int'))  

# Vemos que en el hijo derecho se concentran el resto de las prendas
print("Muestras por clase en el hijo derecho\n", (arbol.tree_.value[hijo_der] * arbol.tree_.n_node_samples[hijo_der]).astype('int'))  
#%%
# Nodo 1 (zapatos y bolsos)
print("Nodo: 1")
print("El atributo utilizado es el pixel:", arbol.tree_.feature[1]) # Este es el pixel decisivo en el primer corte
print("Con corte:", arbol.tree_.threshold[1]) # Este el umbral
#%%
hijo_izq = arbol.tree_.children_left[1] # Nodo 2
hijo_der = arbol.tree_.children_right[1] # Nodo 9

# Vemos que en el hijo izquierdo no sobreviven los bolsos (clase 8)
print("Muestras por clase en el hijo izquierdo\n", (arbol.tree_.value[hijo_izq] * arbol.tree_.n_node_samples[hijo_izq]).astype('int'))  

# Están la mayoría de los bolsos acá
print("Muestras por clase en el hijo derecho\n", (arbol.tree_.value[hijo_der] * arbol.tree_.n_node_samples[hijo_der]).astype('int'))  
#%%
# Vemos que en el nodo 9 y todas sus ramificaciones prevalencen los bolsos
hijo_izq = arbol.tree_.children_left[9]
hijo_izq = arbol.tree_.children_right[9]
print("Nodo 9:")
print(labels[np.argmax(arbol.tree_.value[9])])
print("Hijo izquierdo:")
print(labels[np.argmax(arbol.tree_.value[hijo_izq])])
print("Hijo derecho:")
print(labels[np.argmax(arbol.tree_.value[hijo_der])])
#%%
# Nodo 24 es el que separa entr bolsos y buzos
hijo_izq = arbol.tree_.children_left[24]
hijo_der = arbol.tree_.children_right[24]
print("Nodo 24")

# Este es el pixel que usa para separarlo
print("Pixel:",arbol.tree_.feature[24]) 

print("Umbral:",arbol.tree_.threshold[24]) 
print("Hijo izquierdo:")
print(labels[np.argmax(arbol.tree_.value[hijo_izq])])
print("Hijo derecho:")
print(labels[np.argmax(arbol.tree_.value[hijo_der])])
#%%
print("Pixel:",arbol.tree_.feature[8]) # Es hoja (su feature es negativo)
# Lo clasifica como bota
print("Clase:",labels[np.argmax(arbol.tree_.value[8])]) 

# Hay mucha diferencia entre bota y las otras clases!
print("Muestras por clase\n", (arbol.tree_.value[8] * arbol.tree_.n_node_samples[8]).astype('int'))  
#%%
print("Pixel:",arbol.tree_.feature[27]) # Es hoja (su feature es negativo)
# Lo clasifica como buzo
print("Clase:",labels[np.argmax(arbol.tree_.value[27])]) 

# La mezcla es muy heterogénea.
print("Muestras por clase\n", (arbol.tree_.value[27] * arbol.tree_.n_node_samples[27]).astype('int'))  
#%% comparación de árboles
alturas = list(range(1, 11))
#%%
# Evaluación con Gini
resultados_gini, promedios_gini = evaluar_arboles(X_dev, y_dev, alturas,"gini")
print("Promedios Gini:", promedios_gini)
#%%
# Evaluación con Entropy
resultados_entropy, promedios_entropy = evaluar_arboles(X_dev, y_dev, alturas,"entropy")
print("Promedios Entropy:", promedios_entropy)
#%%
# Evaluación con Log Loss
resultados_log, promedios_log = evaluar_arboles(X_dev, y_dev, alturas,"log_loss")
print("Promedios Log Loss:", promedios_log)
#%% plots de criterios y alturas
x = np.arange(1,11)
entropy = resultados_entropy.mean(axis=0)
gini = resultados_gini.mean(axis=0)
log_loss = resultados_log.mean(axis=0)

plt.plot(x, entropy, '-o', label="entropy")
plt.plot(x, gini, '-^', label="gini")
plt.plot(x, log_loss, '--', label="log_loss", c='red')

plt.xlabel("Altura")
plt.ylabel("Exactitud")
plt.title("Exactitud de árboles según altura")

plt.legend()
plt.savefig("arboles v altura")
plt.show()
#%% explorar el mejor modelo
arbol = tree.DecisionTreeClassifier(max_depth=10, criterion="entropy")
arbol.fit(X_dev, y_dev)
pred = arbol.predict(X_eval)
#%% métricas
score = accuracy_score(y_eval, pred)
confusion = confusion_matrix(y_eval, pred)
confusion_img = ConfusionMatrixDisplay(confusion_matrix=confusion,
                              display_labels=list(range(10)))

confusion_img.plot()
plt.show()
