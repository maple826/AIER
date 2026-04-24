
## 🎯 Usage

### Installation

Install dependencies:
```bash
❯ conda env create -f environment.yml
❯ conda activate AdaQR
```

### Download Models and Datasets

```bash
# Download Embdding Models, take BGE-M3 as an example.
> huggingface-cli download --resume-download BAAI/bge-m3 --local-dir ./bge-m3
# Download BRIGHT Benchmark Datasets
> huggingface-cli download --repo-type dataset --resume-download xlangai/BRIGHT --local-dir ./BRIGHT
```
### Run Dense Retriever
Including both pre-training and fine-tuning stage
```bash
> python run_ExplicitReasoner.py --rewrite_llm deepseekv32 --embedding_model bge-m3
```

### Run  AIER
Train Dense Reasoner first and then run AdaQR
```
> python run_ExplicitReasoner.py --rewrite_llm deepseekv32 --embedding_model bge-m3
> python run_AIER.py --rewrite_llm deepseekv32 --embedding_model bge-m3 --dataset BRIGHT --threshold 0.7
```
