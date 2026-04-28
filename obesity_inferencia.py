# Inferencia: recebe os dados de um paciente novo
# e diz a qual cluster ele pertence.

import pickle

import pandas as pd

cluster_model = pickle.load(open('cluster_obesity.pkl', 'rb'))
normalizador = pickle.load(open('normalizador_obesity.pkl', 'rb'))
colunas = pickle.load(open('colunas_obesity.pkl', 'rb'))

colunas_numericas = ['Age', 'Height', 'Weight',
                     'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
colunas_categoricas = ['Gender', 'family_history_with_overweight',
                       'FAVC', 'CAEC', 'SMOKE', 'SCC',
                       'CALC', 'MTRANS']


def inferir_cluster(paciente: dict) -> int:
    """Recebe um dicionario com os dados do paciente e retorna o cluster."""
    df = pd.DataFrame([paciente])

    num = pd.DataFrame(
        normalizador.transform(df[colunas_numericas]),
        columns=colunas_numericas
    )
    cat = pd.get_dummies(df[colunas_categoricas], prefix_sep='_', dtype=int)

    paciente_norm = num.join(cat).reindex(columns=colunas, fill_value=0)

    return int(cluster_model.predict(paciente_norm)[0])


if __name__ == '__main__':
    novo_paciente = {
        'Age': 25,
        'Height': 1.75,
        'Weight': 80,
        'FCVC': 2,
        'NCP': 3,
        'CH2O': 2,
        'FAF': 1,
        'TUE': 1,
        'Gender': 'Male',
        'family_history_with_overweight': 'yes',
        'FAVC': 'yes',
        'CAEC': 'Sometimes',
        'SMOKE': 'no',
        'SCC': 'no',
        'CALC': 'Sometimes',
        'MTRANS': 'Public_Transportation'
    }

    cluster = inferir_cluster(novo_paciente)

    print('Paciente analisado:')
    for k, v in novo_paciente.items():
        print(f'  {k}: {v}')
    print()
    print(f'>> Cluster do paciente: {cluster}')
