# Descricao dos clusters - mostra o "perfil medio" de cada segmento
# desnormalizando os centroides do modelo treinado.

import pickle

import pandas as pd

cluster_model = pickle.load(open('cluster_obesity.pkl', 'rb'))
normalizador = pickle.load(open('normalizador_obesity.pkl', 'rb'))
colunas = pickle.load(open('colunas_obesity.pkl', 'rb'))

colunas_numericas = ['Age', 'Height', 'Weight',
                     'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']

# Cada coluna categorica virou varias colunas one-hot do tipo "Gender_Male".
# Aqui agrupamos elas de volta pelo prefixo para reverter depois.
prefixos_categoricos = {
    'Gender': [],
    'family_history_with_overweight': [],
    'FAVC': [],
    'CAEC': [],
    'SMOKE': [],
    'SCC': [],
    'CALC': [],
    'MTRANS': []
}

for c in colunas:
    if c in colunas_numericas:
        continue
    for prefixo in prefixos_categoricos:
        if c.startswith(prefixo + '_'):
            prefixos_categoricos[prefixo].append(c)
            break

centroides = pd.DataFrame(cluster_model.cluster_centers_, columns=colunas)

# Numericas: voltam para a escala original via inverse_transform
num_desnorm = pd.DataFrame(
    normalizador.inverse_transform(centroides[colunas_numericas]),
    columns=colunas_numericas
)

# Categoricas: para cada cluster, escolhe a categoria de maior peso no centroide
cat_desnorm = pd.DataFrame()
for prefixo, cols in prefixos_categoricos.items():
    if not cols:
        continue
    escolhidos = centroides[cols].idxmax(axis=1)
    cat_desnorm[prefixo] = escolhidos.str.replace(prefixo + '_', '', regex=False)

# Transpoe para clusters virarem colunas - bem mais legivel no terminal
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

num_view = num_desnorm.round(2).T
num_view.columns = [f'Cluster {i}' for i in num_view.columns]

cat_view = cat_desnorm.T
cat_view.columns = [f'Cluster {i}' for i in cat_view.columns]

print('=' * 80)
print('DESCRICAO DOS CLUSTERS (perfil medio de cada segmento)')
print('=' * 80)
print()
print('--- Atributos numericos ---')
print(num_view.to_string())
print()
print('--- Atributos categoricos ---')
print(cat_view.to_string())
print()
print(f'Numero total de clusters: {len(num_desnorm)}')
