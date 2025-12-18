# Introduction

This repository contains planning process based on MPCC (Model Predictive Contouring Control) with different system dynamic model. In addition, the weights of each item in the planner's cost function can be trained using the differentiable MPC algorithm, modified based on the repository [differentiable-mpc](https://github.com/locuslab/differentiable-mpc.git).


# List of components
* `diff_mpc_solver`: Solver for mpcc planner using differentiable MPC algorithm.
* `planner`: This folder contains the planner based on MPCC algorithm. file with optimization and vehicle parameters.
* `system_model`: This folder contains the system dynamic models for planner, including single-track kinematic models for the car $\rightarrow$ `STK_commonroad_torch.py` and single-track dynamic models for the car $\rightarrow$ `STD_commonroad_torch.py`.  Each script also includes the differential form for differentiable mpc.
* `maps`: cleaned tracks with clear track boundaries.
* `params`: This folder contains a parameter file with optimization and vehicle parameters.
* `visualization`: Some scripts for visualizing simulation and real car test results.
* `utils`: Some utils scripts for planning.
* `test`: Some scripts for testing the feasibility of the code and the system's computing time.


# Getting Started
We recommend installing the simulation inside a virtualenv. You can install the environment by running:

```bash
virtualenv planner-venv
source planner-venv/bin/activate
cd Planning
pip3 install -r requirements.txt
```

The maps folder should contain: clean orbit images and corresponding yaml files obtained through slam_toolbox or other methods. Interpolated and smoothed centerlines and corresponding spline files obtained through [centerline_generation](https://github.com/WeiqiLyu/centerline_generation.git).

You can then perform open-loop testing by running the following script (e.g. planner with simple dynamics):

```bash
cd planner
python3 mpcc_STK_planner.py
```

## Training
There are two modes for training weight coefficients: for complex dynamic system equations $\rightarrow$ `train:compute_loss_complex` and for simple dynamic system equations $\rightarrow$ `train:compute_loss_complex`. 
If you need to randomly generate weight values as initial values, you need to set TRAIN to True in the corresponding script $\rightarrow$ `Planner/mpcc_planner` or $\rightarrow$ `Planner_simple/mpcc_planner`.
