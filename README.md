# Recuperação de IA - Mini projeto (RAG, Fine-tuning e Solução de mercado)

Aluno: Isack Otavio Vasconcelos Souza - Faculdade Senac, turma 047, 4º semestre
Professor: Heuryk Wylk - UC Inteligência Artificial

Cenário: assistente de atendimento da loja fictícia **InovaTech**.

## Estrutura

```
requisitos.txt
pratica/
  rag/           Atividade A - rag.py, documentos/ (5 arquivos), README.md
  fine-tuning/   Atividade B - dataset.csv, comum.py, finetuning_classificacao.py,
                 finetuning_lora.py, README.md
  solucao/       Atividade C - app.py, README.md
evidencias/      prints e logs de execução (preencher após rodar)
```

## Instalação

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/Mac:  source .venv/bin/activate
pip install -r requisitos.txt
```

Na primeira execução os modelos são baixados do Hugging Face (internet necessária):
`paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) e `neuralmind/bert-base-portuguese-cased` (~440 MB).

## Ordem de execução

```bash
cd pratica/rag
python rag.py --testes               # Atividade A (gera resultados_rag.md)

cd ../fine-tuning
python finetuning_classificacao.py   # Atividade B (baseline + BERTimbau completo)
python finetuning_lora.py            # Atividade B (variante LoRA)

cd ../solucao
python app.py --demo                 # Atividade C (usa o modelo treinado na B)
python app.py                        # modo interativo
```

Dica: sem GPU, rode a Atividade B no Google Colab (GPU T4 gratuita) e baixe a pasta
`modelo_bertimbau/` para `pratica/fine-tuning/`.

## Reprodutibilidade
Semente fixa (42), divisão estratificada 100/25/25 e hiperparâmetros registrados em
`pratica/fine-tuning/resultados/metricas_*.json`.

## Google Colab
Abra `Recuperacao_IA_Colab.ipynb` no Colab (GPU T4), informe a URL do repositório (ou envie o .zip) e execute as células em ordem.
Os modelos treinados (`modelo_*`) não vão para o GitHub (estão no `.gitignore`); os resultados em `evidencias/` sim.
