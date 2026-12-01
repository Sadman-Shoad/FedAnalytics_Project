# Implementation and research notes

The package retains the supplied dashboard, downloads the official ABO listings and small-image archives, creates a fixed stratified 80/20 global train/test split, and runs Flower FedAvg with a frozen ImageNet MobileNetV2 backbone and trainable classifier head. Experiment configs cover E1 IID baseline, E2 Dirichlet non-IID, E3 5/10/20 clients, E4 epsilon 0.5/1/2/4/8, and E5 local epochs 1/2/5.

First run: install Python 3.11, double-click `run.bat` on Windows or run `./run.sh` on Linux. The small-image archive is about 3 GB, plus extracted storage. The model downloads ImageNet weights on first training run.

Dataset source: https://amazon-berkeley-objects.s3.amazonaws.com/index.html. License CC BY 4.0; attribute Amazon.com and cite the ABO CVPR 2022 paper. The setup stops if any class has fewer than 20 usable examples; it never fabricates images or silently relabels classes.

**Research limitations to resolve before publication:** DP accountant currently assumes Poisson-subsampled Gaussian steps while the optimizer pipeline uses shuffled minibatches. Validate or replace the sampling mechanism before formal epsilon claims. This is example-level privacy within simulated clients, not client-level/organization-level DP. There is no secure aggregation. Byte counters estimate model-array payload sizes rather than full transport bytes. Flower Ray simulation is experimental on native Windows; use WSL2 if it fails. CPU runs may be slow; begin with 2–3 rounds.

For a sequential experiment sweep, start the dashboard and run `run_all_experiments.bat` (Windows) or `./run_all_experiments.sh 10 42,43,44` (Linux). The 3-seed full matrix is compute-intensive on CPU.
