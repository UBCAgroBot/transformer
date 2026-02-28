## LLM Training: Transformer 

**Details:** this project involves building and training Transformer models from scratch, with a focus on code quality and performance optimization. The team will primarily use PyTorch (the team can also choose to use Jax/Flax instead of Pytorch, but it will be harder) to implement the architecture, utilizing `jaxtyping` for tensor shape checking. The goal is to optimize for iteration time and scalability.

**Team Size:** 3

**Progression**

1. implement the core Transformer architecture in PyTorch or Jax. (use `tiktoken` as tokenizer for now)  
2. train a baseline model on a standard dataset to verify correctness.  
3. optimize the training loop for throughput using `torch.compile` and mixed precision training.  
4. implement Distributed Data Parallel (or Jax equivalent) to enable multi-GPU training.  
5. (stretch) scale up the implementation (we can try \~80M parameters with 4x V100s for a couple of days).   
6. (stretch) implement Rotary Position Embeddings to improve relative position handling.

**Technologies**

* **Languages:** Python  
* **Libraries & Frameworks:** PyTorch, Jaxtyping  
* **References**  
* Primary Guide: [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)  
* Scaling up: [Let's reproduce GPT-2](https://www.youtube.com/watch?v=l8pRSuU81PU)  
* Another cool guide: [GPT in 60 Lines of NumPy](https://jaykmody.com/blog/gpt-from-scratch/)
