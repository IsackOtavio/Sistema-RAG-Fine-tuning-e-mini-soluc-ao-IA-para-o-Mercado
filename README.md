<div align="center">

# 🤖 Assistente Inteligente InovaTech — RAG, Fine-Tuning & Solução Integrada

**Sistema de atendimento automatizado combinando classificação de intenções (BERTimbau / LoRA) com recuperação semântica de documentos (FAISS + Embeddings).**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Transformers%20%7C%20PEFT-FFD21E?logo=huggingface&logoColor=black)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-00599C)

[Sobre o Projeto](#-sobre-o-projeto) •
[Arquitetura](#-arquitetura-da-solução) •
[Estrutura do Repositório](#-estrutura-do-repositório) •
[Instalação](#-instalação) •
[Como Executar](#-como-executar)

</div>

---

## 📌 Sobre o Projeto

Este repositório contém o desenvolvimento prático da disciplina de **Inteligência Artificial** (Faculdade Senac — Turma 047, 4º Semestre | Prof. Heuryk Wylk), focado na construção de um assistente virtual para a loja fictícia **InovaTech**.

O projeto resolve o problema de triagem manual e respostas repetitivas no suporte ao cliente integrando duas abordagens modernas de NLP:
1. **Recuperação Aumentada por Geração (RAG):** Responde dúvidas com base estrita na documentação oficial da loja, citando as fontes e evitando alucinações.
2. **Fine-Tuning de Modelos de Linguagem:** Classifica automaticamente a intenção da mensagem do cliente em 5 categorias (`entrega`, `troca_devolucao`, `pagamento`, `garantia_suporte`, `produtos`) utilizando o modelo **BERTimbau** (treino completo e via adaptadores **LoRA**).

---

## ⚙️ Arquitetura da Solução

```text
Mensagem do Cliente
        │
        ▼
┌───────────────────────────────────────────┐
│  1. Classificador (BERTimbau / LoRA)      │ ──► Identifica a categoria (ex: "pagamento")
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│  2. Busca Vetorial (Embeddings + FAISS)   │ ──► Prioriza o documento da categoria prevista
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│  3. Geração de Resposta (Extrativa / LLM) │ ──► Devolve resposta com citação de fontes [n]
└───────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────┐
│  4. Auditoria & Transbordo Humano         │ ──► Salva log em CSV ou encaminha se confiança < 50%
└───────────────────────────────────────────┘
```

---

## 📂 Estrutura do Repositório

```text
📦 Recuperacao_IA_Isack_Otavio_Vasconcelos_Souza
├── 📄 requisitos.txt                  # Dependências do projeto
├── 📁 evidencias/                     # Prints e logs de execução
└── 📁 pratica/
    ├── 📁 rag/                        # Atividade A: Sistema RAG
    │   ├── 📄 rag.py                  # Pipeline de chunking, embeddings, FAISS e geração
    │   ├── 📄 README.md               # Documentação técnica do módulo RAG
    │   └── 📁 documentos/             # Base de conhecimento oficial da InovaTech (5 .txt)
    │       ├── 01_entregas_e_prazos.txt
    │       ├── 02_trocas_e_devolucoes.txt
    │       ├── 03_formas_de_pagamento.txt
    │       ├── 04_garantia_e_suporte_tecnico.txt
    │       └── 05_catalogo_de_produtos.txt
    │
    ├── 📁 fine-tuning/                # Atividade B: Classificação de Intenções
    │   ├── 📄 dataset.csv             # 150 exemplos rotulados (30 por classe)
    │   ├── 📄 comum.py                # Splits estratificados, treino PyTorch e métricas
    │   ├── 📄 finetuning_classificacao.py # Baseline (TF-IDF + LR) e Fine-Tuning completo
    │   ├── 📄 finetuning_lora.py      # Fine-Tuning eficiente com LoRA (PEFT)
    │   └── 📄 README.md               # Detalhes de hiperparâmetros e saídas
    │
    └── 📁 solucao/                    # Atividade C: Assistente Integrado
        ├── 📄 app.py                  # Aplicação CLI que une Classificador + RAG + Log
        └── 📄 README.md               # Documentação da solução de mercado
```

---

## 🚀 Instalação

### 1. Clone o repositório e crie o ambiente virtual

```bash
git clone https://github.com/SEU-USUARIO/SEU-REPOSITORIO.git
cd SEU-REPOSITORIO

python -m venv .venv
```

Ative o ambiente virtual:
* **Windows:** `.venv\Scripts\activate`
* **Linux / macOS:** `source .venv/bin/activate`

### 2. Instale as dependências

```bash
pip install -r requisitos.txt
```

> **Nota:** Na primeira execução, os modelos `paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) e `neuralmind/bert-base-portuguese-cased` (~440 MB) serão baixados automaticamente do Hugging Face.

---

## ▶️ Como Executar

Siga a ordem abaixo para treinar os modelos e rodar o assistente completo:

### Atividade A — Sistema RAG (`pratica/rag`)

```bash
cd pratica/rag

# Executa bateria com 8 perguntas de teste e gera resultados_rag.md/.json
python rag.py --testes

# Faz uma pergunta pontual
python rag.py -p "Qual o prazo de entrega para Recife?"

# Modo interativo
python rag.py
```

### Atividade B — Fine-Tuning (`pratica/fine-tuning`)

```bash
cd ../fine-tuning

# Roda o baseline (TF-IDF + Regressão Logística) e o Fine-Tuning completo do BERTimbau
python finetuning_classificacao.py

# Roda a variante PEFT com LoRA (r=8, alpha=16)
python finetuning_lora.py
```
*Os gráficos (`matriz_*.png`, `curva_*.png`), métricas (`metricas_*.json`) e a tabela consolidada (`comparativo.md`) serão salvos em `pratica/fine-tuning/resultados/`.*

> 💡 **Sem GPU local?** Execute os scripts da Atividade B no Google Colab (GPU T4) e copie a pasta `modelo_bertimbau/` gerada para `pratica/fine-tuning/`.

### Atividade C — Assistente Integrado (`pratica/solucao`)

```bash
cd ../solucao

# Executa demonstração automática com 6 cenários reais e gera atendimentos_log.csv
python app.py --demo

# Inicia o chat interativo no terminal
python app.py
```

#### Opções Avançadas de Execução
| Comando | Descrição |
| :--- | :--- |
| `python app.py --geracao llm` | Usa a API da Anthropic (`ANTHROPIC_API_KEY`) para redigir respostas naturais em vez do modo extrativo. |
| `python app.py --embeddings tfidf --classificador baseline` | Modo leve/offline: roda sem baixar modelos pesados do Hugging Face. |

---

## 📊 Reprodutibilidade & Metodologia

* **Semente aleatória:** Fixada em `42` em todas as etapas (`random`, `numpy`, `torch`).
* **Divisão do Dataset:** Estratificada em **100 treino / 25 validação / 25 teste** (total de 150 frases balanceadas).
* **Chunking RAG:** Segmentação por frases completas com tamanho máximo de `500` caracteres e `overlap` de `100` caracteres (20%), indexados via `FAISS IndexFlatIP` (similaridade de cosseno).

---

## 👨‍💻 Autor

**Isack Otavio Vasconcelos Souza**  
Estudante de Análise e Desenvolvimento de Sistemas — Faculdade Senac
