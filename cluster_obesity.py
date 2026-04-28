# Treinamento do modelo de clusters - base de obesidade (UCI 544)
# Prova de Sistemas Inteligentes Avancados - 28/04

import math
import pickle

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

dados = pd.read_csv('data/ObesityDataSet_raw_and_data_sinthetic.csv')

# Separa colunas numericas das categoricas. Tiramos NObeyesdad (rotulo)
# porque clustering e nao supervisionado e o paciente novo nao traz isso.
colunas_numericas = ['Age', 'Height', 'Weight',
                     'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
colunas_categoricas = ['Gender', 'family_history_with_overweight',
                       'FAVC', 'CAEC', 'SMOKE', 'SCC',
                       'CALC', 'MTRANS']

dados_num = dados[colunas_numericas]
dados_cat = dados[colunas_categoricas]

# Numericas vao para o MinMax e o normalizador e salvo para a inferencia
scaler = MinMaxScaler()
normalizador = scaler.fit(dados_num)
pickle.dump(normalizador, open('normalizador_obesity.pkl', 'wb'))

dados_num_norm = pd.DataFrame(
    normalizador.transform(dados_num),
    columns=colunas_numericas
)

# Categoricas viram one-hot
dados_cat_norm = pd.get_dummies(dados_cat, prefix_sep='_', dtype=int)

dados_norm = dados_num_norm.join(dados_cat_norm)

# Salva tambem a ordem final das colunas - a inferencia precisa
# montar o vetor exatamente nessa estrutura
pickle.dump(list(dados_norm.columns), open('colunas_obesity.pkl', 'wb'))

# Metodo do cotovelo: roda o KMeans para varios K e mede a distorcao
distortions = []
K = range(1, 16)
for i in K:
    modelo = KMeans(n_clusters=i, random_state=42, n_init=10).fit(dados_norm)
    distortions.append(
        sum(np.min(cdist(dados_norm, modelo.cluster_centers_, 'euclidean'),
                   axis=1)) / dados_norm.shape[0]
    )

# K otimo = ponto da curva mais distante da reta que liga os extremos
x0, y0 = K[0], distortions[0]
xn, yn = K[-1], distortions[-1]
distances = []
for i in range(len(distortions)):
    x, y = K[i], distortions[i]
    num = abs((yn - y0) * x - (xn - x0) * y + xn * y0 - yn * x0)
    den = math.sqrt((yn - y0) ** 2 + (xn - x0) ** 2)
    distances.append(num / den)

numero_clusters_otimo = K[distances.index(np.max(distances))]
print('Numero otimo de clusters:', numero_clusters_otimo)

# Treina o modelo final e salva
cluster_model = KMeans(
    n_clusters=numero_clusters_otimo,
    random_state=42,
    n_init=10
).fit(dados_norm)

pickle.dump(cluster_model, open('cluster_obesity.pkl', 'wb'))
print('Modelo salvo em cluster_obesity.pkl')
