# hybridKT

## Preparation

1. Prepare the environment: 

   pip install -r requirements.txt

2. Prepare the pre-trained huggingface model of Qwen2.5-7B-Instruct/ (https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).


## Train hybridKT

Train hybridKT with two A100 GPUs on Think dataset:

```sh
sh train_think.sh
```

Train hybridKT with two A100 GPUs on Math-G7 dataset:

```sh
sh train_think.sh
```

Note that: set the `llm_path` argument with your own directory path of the Qwen2.5 model.

##### Evaluate hybridKT

Test hybridKT with a single A100 GPU on Think dataset:

```sh
sh test_think.sh
```
