# Clusterização de Níveis de Obesidade

Este repositório contém a solução do exercício prático de Modelos Não Supervisionados (K-Means) desenvolvido para a disciplina de Sistemas Inteligentes Avançados — Prova de 28/04.

## Objetivo do Projeto

Treinar um modelo de clusterização capaz de agrupar pacientes com base em hábitos alimentares e condição física, criar perfis descritivos para cada segmento encontrado e realizar a inferência do cluster de um paciente desconhecido.

A base utilizada é a [Estimation of Obesity Levels Based On Eating Habits and Physical Condition](https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition), do UCI Machine Learning Repository, com 2111 registros e 17 atributos (8 numéricos e 8 categóricos, mais o rótulo `NObeyesdad`).

## Estrutura do Código

O projeto segue o padrão modular procedural visto na Aula 6 (base Iris), com 3 scripts independentes que se comunicam por arquivos pickle:

- `cluster_obesity.py` — módulo de **treinamento**: carrega o CSV, normaliza atributos numéricos com `MinMaxScaler` e categóricos com `pd.get_dummies`, descobre o K ótimo pelo método do cotovelo (maior distância à reta que liga o primeiro e o último ponto da curva de distorções) e salva o modelo treinado.
- `descritor_cluster_obesity.py` — módulo de **descrição dos segmentos**: carrega o modelo, desnormaliza os centróides numéricos com `inverse_transform` e reverte o one-hot encoding pegando a categoria de maior peso em cada grupo, exibindo o perfil médio de cada cluster.
- `obesity_inferencia.py` — módulo de **inferência**: recebe um dicionário com os dados de um paciente desconhecido, aplica o mesmo pipeline de normalização do treinamento e retorna a qual cluster o paciente pertence.
- `data/ObesityDataSet_raw_and_data_sinthetic.csv` — dataset original.

> **Decisão de modelagem:** o atributo `NObeyesdad` (rótulo do nível de obesidade) **não foi usado no treinamento**, pois clustering é uma técnica não-supervisionada e o paciente novo na inferência não dispõe desse atributo. Ele pode ser utilizado posteriormente apenas para interpretação dos clusters descobertos.

## Como Executar

### Pré-requisitos

```bash
pip install -r requirements.txt
```

### Pipeline completo

No terminal, dentro da pasta do projeto, execute em ordem:

```bash
# 1. Treinamento (gera os arquivos .pkl) — só precisa rodar uma vez
python cluster_obesity.py

# 2. Descrição dos clusters encontrados
python descritor_cluster_obesity.py

# 3. Inferência do cluster de um paciente novo
python obesity_inferencia.py
```

O script de treinamento descobre automaticamente o número ideal de clusters (resulta em **K=6**) e gera 3 pickles (`cluster_obesity.pkl`, `normalizador_obesity.pkl`, `colunas_obesity.pkl`) que são reutilizados pelos outros dois módulos.

## Resultados (Perfis dos Clusters)

O modelo identificou 6 perfis distintos de pacientes. Sumário dos centróides (após desnormalização):

| Cluster | Idade | Altura | Peso  | Gênero | Histórico familiar | Transporte             |
|---------|-------|--------|-------|--------|--------------------|------------------------|
| 0       | ~25   | 1.66   | ~101  | Female | yes                | Public_Transportation  |
| 1       | ~30   | 1.77   | ~93   | Male   | yes                | Automobile             |
| 2       | ~23   | 1.77   | ~93   | Male   | yes                | Public_Transportation  |
| 3       | ~22   | 1.72   | ~88   | Male   | yes                | Public_Transportation  |
| 4       | ~21   | 1.62   | ~54   | Female | no                 | Public_Transportation  |
| 5       | ~25   | 1.64   | ~70   | Female | yes                | Public_Transportation  |

Interpretação resumida:

- **Cluster 0** — mulheres jovens com peso elevado e histórico familiar de sobrepeso.
- **Cluster 1** — homens adultos com sobrepeso e uso de automóvel.
- **Cluster 2** — homens jovens com sobrepeso, transporte público.
- **Cluster 3** — homens jovens com sobrepeso moderado e baixo consumo de álcool.
- **Cluster 4** — mulheres jovens de peso baixo e sem histórico familiar.
- **Cluster 5** — mulheres adultas de peso intermediário.

## Como Testar a Inferência

Edite o dicionário `novo_paciente` no bloco `if __name__ == '__main__':` do `obesity_inferencia.py` e rode novamente. Valores válidos por coluna:

| Coluna                            | Tipo   | Valores válidos                                                       |
|-----------------------------------|--------|-----------------------------------------------------------------------|
| `Age`                             | número | idade em anos                                                         |
| `Height`                          | número | altura em metros                                                      |
| `Weight`                          | número | peso em kg                                                            |
| `FCVC`                            | número | 1 a 3 (frequência de vegetais)                                        |
| `NCP`                             | número | número de refeições principais                                        |
| `CH2O`                            | número | 1 a 3 (litros de água por dia)                                        |
| `FAF`                             | número | 0 a 3 (atividade física)                                              |
| `TUE`                             | número | 0 a 2 (tempo em tela)                                                 |
| `Gender`                          | texto  | `Male`, `Female`                                                      |
| `family_history_with_overweight`  | texto  | `yes`, `no`                                                           |
| `FAVC`                            | texto  | `yes`, `no`                                                           |
| `CAEC`                            | texto  | `no`, `Sometimes`, `Frequently`, `Always`                             |
| `SMOKE`                           | texto  | `yes`, `no`                                                           |
| `SCC`                             | texto  | `yes`, `no`                                                           |
| `CALC`                            | texto  | `no`, `Sometimes`, `Frequently`, `Always`                             |
| `MTRANS`                          | texto  | `Public_Transportation`, `Walking`, `Automobile`, `Motorbike`, `Bike` |
