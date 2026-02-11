
# Diffusion for Sparse Regression Codes

## General Information

File index:
- `codes.py` - contains all the code for the actual encoding algorithms.
- `store.py` - contains code for running tests for performance. Data is stored in `data.tsv`. 
- `plots.py` - code for generating the plots. The plots are generated in the `images` folder.
- `graphics` - folder containing diagrams used for presentations.

Required packages: `numpy`, `matplotlib`, `scipy`.

The entry point is: `python plots.py`.

## File format

The columns of the `data.tsv` file are:
1. Algorithm details
2. Number of trials ran for the configuration
3. `D` - Average distortion $||y-A\hat{\beta}||^2/n$ 
4. `sD` - Stadard deviation of distortion 
5. `u` - Uncertainty (the average ratio between the maximum entry in each section of $\beta$ and its value in $\hat{\beta}$)
6. `su` - Standard deviation of uncertainty
7. `qe` - Quantization error $||\beta - \hat{\beta}||^2/n$
8. `sqe` - Standard deviation of quantization error

The algorithm details are in a custom format that is human readable, which gets translated into a dictionary.
The object must start with the type of algorithm to run, then the details of the code. The details of the code contain the sizes and power allocation method. Object can be nested into each other, with fields separated by semicolons, and an optional type at the start.

Example of a semantically correct algorithm representations: 
- `(dif0; code=(M=32; L=128; n=1613; pa=(mod; a=0.85000; f=0.70000)); amp_iters=15; t=1.00000; delta=0.10000; lambda=1.00000)`
- `(amp; code=(M=32; L=128; n=1613; pa=ideal); factor=0.6; iters=20; lambda=1.05)`

The types are:
- `amp` - Run one amp iteration. Required `factor`, `iters` and `lambda` arguments.
- `dif0` - Run diffusion without any correction terms.
- `difa` - Run diffusion with correct correction terms, $A\beta$ side channel.
- `difb` - Run diffusion with $\beta$ side channel.

The power allocation strategies are:
- `flat` - flat 
- `greedy` - p.a. from the greedy paper
- `ideal` - p.a. from the channel coding paper
- `mod` - modification of `ideal` to flatten at the end ($f$) and have a slower fall off ($a$). 
- `iter` - p.a. from the decimation paper


