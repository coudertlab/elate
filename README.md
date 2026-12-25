ELATE: Elastic tensor analysis
=====

Welcome to [ELATE, the online tool for analysis of elastic tensors](http://progs.coudert.name/elate), developped and maintained by [François-Xavier Coudert](http://coudert.name) at CNRS / Chimie ParisTech.

This repository contains the source code for the web service, which you can use [online here](http://progs.coudert.name/elate).

You can also find here [**a Jupyter notebook explaining how to use the code locally**](https://github.com/coudertlab/elate/blob/master/tutorial.ipynb) (without the website).

If you use the software (the website or the code itself) in published results (paper, conference, etc.), please cite the [corresponding paper (_J. Phys. Condens. Matter_, **2016**, 28, 275201)](https://doi.org/10.1088/0953-8984/28/27/275201).

## Local installation and testing

From the repository root, run `python -m pip install .` in a virtual environment.
For the tutorial, run `python -m pip install --group notebook .` in your Jupyter kernel's environment.
Dependency groups require pip 25.1 or later.

To run the tests, including the comparison with Elasticipy, use

```sh
python -m pip install --only-binary=:all: --group test .
python -m pytest
```

The `ci` group includes the test dependencies, Flake8 and the build tool.
