Previsão de Ativos Financeiros com Redes Neurais LSTM

Objetivo:
Esta atividade tem o objetivo de utilizar redes neurais recorrentes do tipo LSTM (Long Short-Term Memory) para prever o preço de fechamento de cinco grandes ativos do mercado financeiro, analisando tendências e medindo a precisão do modelo através da métrica RMSE.

TECNOLOGIA UTILIZADA:
Linguagem: Python 3.x

BIBLIOTECAS PRINCIPAIS:

TensorFlow/Keras: Construção e treinamento da rede neural profunda.

yfinance: Coleta automatizada de dados históricos via API.

Scikit-Learn: Normalização de dados (MinMaxScaler) e cálculo de métricas de erro.

Matplotlib: Geração de relatórios visuais e gráficos de séries temporais.

Pandas/NumPy: Processamento de matrizes e manipulação de janelas temporais.

ESTRUTURA DO PROJETO:
main.py: Script principal que automatiza o fluxo de coleta, treinamento e avaliação.

/models: Diretório destinado ao armazenamento dos pesos dos modelos (.keras) e normalizadores (.pkl).

/plots: Diretório contendo os gráficos comparativos entre valores reais e previstos.

requirements.txt: Lista de dependências para reprodução do ambiente.

.gitignore: Configuração para exclusão de arquivos temporários e metadados do repositório.

COMO EXECUTAR:

Instale as dependências:
pip install -r requirements.txt

Inicie o processamento:
python main.py

RESULTADOS E ANÁLISE:
O modelo foi configurado com uma janela de observação (lookback) de 30 dias para prever o valor de fechamento do dia subsequente.

| Ativo | RMSE (Erro Médio) | Previsão Próximo Dia |
| :--- | :--- | :--- |
| **AAPL** | 6.93 | $246.27 |
| **MSFT** | 11.71 | $397.08 |
| **GOOGL** | 9.97 | $295.08 |
| **AMZN** | 6.33 | $211.32 |
| **TSLA** | 20.04 | $390.77 |

### Visualização de Desempenho por Ativo

#### Apple (AAPL)
![Resultado AAPL](./plots/resultado_AAPL.png)

#### Microsoft (MSFT)
![Resultado MSFT](./plots/resultado_MSFT.png)

#### Google (GOOGL)
![Resultado GOOGL](./plots/resultado_GOOGL.png)

#### Amazon (AMZN)
![Resultado AMZN](./plots/resultado_AMZN.png)

#### Tesla (TSLA)
![Resultado TSLA](./plots/resultado_TSLA.png)