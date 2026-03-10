# Overview

Large Language Models (LLMs) have revolutionized recommendation agents by providing superior reasoning and flexible decision-making capabilities. However, existing methods mainly follow a passive information acquisition paradigm, where agents either rely on static pre-defined workflows or perform reasoning with constrained information. It limits the agent's ability to identify information sufficiency, often leading to suboptimal recommendations when faced with fragmented user profiles or sparse item metadata. To address these limitations, we propose RecThinker, an agentic framework for tool-augmented reasoning in recommendation, which shifts recommendation from passive processing to autonomous investigation by dynamically planning reasoning paths and proactively acquiring essential information via autonomous tool-use. Specifically, RecThinker adopts an \textit{Analyze-Plan-Act} paradigm, which first analyzes the sufficiency of user-item information and autonomously invokes tool-calling sequences to bridge information gaps between available knowledge and reasoning requirements. We develop a suite of specialized tools for RecThinker, enabling the model to acquire user-side, item-side, and collaborative information for better reasoning and user-item matching. Furthermore, we introduce a self-augmented training pipeline, comprising a Supervised Fine-Tuning (SFT) stage to internalize high-quality reasoning trajectories and a Reinforcement Learning (RL) stage to optimize for decision accuracy and tool-use efficiency. Extensive experiments on multiple benchmark datasets demonstrate that RecThinker consistently outperforms strong baselines in the recommendation scenario.

# Method

we propose **RecThinker**, an agentic framework for tool-augmented reasoning in recommendations. As an investigator agent, it is capable of autonomously analyzing recommendation tasks, identifying the information required for reasoning, and actively obtaining missing evidence through flexible tool invocation. Specifically, RecThinker adopts an Analyze-Plan-Act workflow. Instead of passively processing inputs, the agent first assesses the sufficiency of available user and item information. It then strategically plans and executes tool-calling sequences to acquire missing evidence and bridge the information gap. To support this process, we develop a set of specialized tools for recommendation scenarios to support user preference analysis, item knowledge completion, and collaborative information acquisition. These tools empower the agent to synthesize diverse evidence and perform more accurate user–item matching. Furthermore, to improve the precision of reasoning and reduce redundant tool-use, we introduce a two-stage training strategy to continuously optimize the policy.  We first employ a self-augmentation approach to fine-tune the model using high-quality reasoning trajectories. Subsequently, we apply reinforcement learning to optimize the agent's policy for a deeper and more accurate investigation and more effective tool-usage. Through these components, RecThinker empowers agents to reason more effectively in complex environments and deliver more accurate and transparent recommendations. We conduct comprehensive experiments on multiple real-world datasets, demonstrating the superiority of RecThinker over strong baselines across diverse recommendation scenarios.
  
<p align="center">
  <img src="figures/graph.png" width="95%" />
</p>


# Instructions for Using RecThinker

## Tool preprocess
Preprocess five tools for the subsequent training and inference:

```bash
python vllm_serving.py 
python profile_generation.py
python process_history_memory.py
python generate_simuser_memory.py
python generate_KG.py
```
Using train data to construct tools for the original dataset (CDs) and using tes data to construct tools for the sampled subset (CDs-100-user-dense). 

---

## Training Data Generation
Preprocess five tools for the subsequent training and inference:

```bash
python vllm_serving.py 
python agentic_recommendation_batch.py
```

---

## Self-augmented Supervised Fine-Tuning (SFT)

If you want to fine-tune the model, please follow these steps:

1. **Install ms-swift**  
   Follow the installation instructions [here](https://github.com/modelscope/ms-swift) to build the `ms-swift`.

2. **Prepare Files**  
   - Execute the command script in the directory of `sft/`:
   ```bash
   python extract_best_reasoning.py
   python SFT_data_construction.py
   ```

   - Copy the `sft/ms-swift/examples/train/qlora/bnb/` folder to the same directory of `ms-swift`.  
   - Copy JSON training data files from `sft/data/{dataset}` to the `ms-swift/dataset` directory.  

3. **Run Fine-Tuning**  
   Execute the command script in the directory of `ms-swift/examples/train/qlora/bnb/`:

   ```bash
   bash train-qwq-cd.sh
   ```
---
## GRPO Training

Our GRPO training method is built on top of the open-source project [verl](https://github.com/verl-project/verl). We use the version 0.6.1 to conduct our experiments. Special thanks to the verl team for their great work!

### Environment Setup

Please follow the official instructions to set up the verl environment. It is recommended to create a new Conda environment to avoid library conflicts.

Moreover, please follow the requirements in `rl/verl/extra_requirements.txt` to install langgraph dependencies.

### Hard sample generation
```bash
cd rl
python extract_notbestreason.py
python get_hard_user_pool.py
cd ..
python vllm_serving.py 
python agentic_recommendation_batch_extract_hardrldata.py
```

### File Preparation


- Copy the following files into the open-r1 project directory:

| Source Path                   | Destination Path                 |
|------------------------------|--------------------------------|
| `rl/verl/examples/data_preprocess/amazon_CDS_hard.py` | `verl/examples/data_preprocess/`                |
| `rl/verl/recipe/langgraph_agent`             | `verl/recipe/`           |
| `rl/verl/verl/utils/reward_score/__init__.py `             | Replace `verl/verl/utils/reward_score/__init__.py` |
| `rl/verl/verl/utils/reward_score/recommendation.py` | `verl/verl/utils/reward_score/` |
| `output/CDs/CDs.notbest_reasoning.jsonl` | `verl/data/CDs` |
| `output/CDs/hard_sample_user_afterselection.json` | `verl/data/CDs` |


- Run the dataprocess command in the root directory of `verl`:

```bash
python examples/data_preprocess/amazon_CDS_hard.py
```

### Run GRPO Training

Run the training command in the root directory of `verl`:

```bash
bash recipe/langgraph_agent/recommend/run_qwq_32b.sh
```

## Inference Testing

```bash
python vllm_serving.py 
python agentic_recommendation_test.py
```
