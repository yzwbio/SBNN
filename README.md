# SBNN

SBNN (Support Bio-sequence Neural Network) predicts nucleic acid modification sites using alignment features, a Transformer encoder for each flank, and a CNN classifier.

## Installation

With Conda installed, run the following on Linux or macOS. The environment includes PyTorch and the abPOA command-line tool.

```bash
git clone https://github.com/yzwbio/SBNN.git
cd SBNN
conda env create -f environment.yml
conda activate sbnn
```

## Example: task 9101

The FASTA files and labels are in `datasets/9101/`. In [1_workflow.py](generate_support_biosequence/1_workflow.py), set these two values under `if __name__ == "__main__":`:

```python
task_num_list = [9101]
consensus_sequences_num = 2
```

Run preprocessing from `datasets/`, then train from the repository root:

```bash
cd datasets
python ../generate_support_biosequence/1_workflow.py
cd ..
python -c "from train import train; train(9101, 62, 2, 0.1)"
```

This example uses [config_62.yaml](configs/config_62.yaml) and writes metrics to `logs/9101/`. Keep the consensus limit and frequency identical in both steps. abPOA 1.5.7 accepts limits from 1 to 10, so the original scripts' default of 100 will fail.
