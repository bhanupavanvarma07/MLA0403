# Machine Learning Lab Experiments

Run any experiment from this folder with `python3 EXP1.py` through `python3 EXP50.py`.
The 50 scripts use synthetic data or datasets bundled with scikit-learn; they do not
download datasets or pretrained weights. PyTorch is used for the neural-network
demonstrations, and `ml_lab_utils.py` contains helpers shared by the small MLP labs.

Install the listed packages into the Python environment used to run the scripts:

```bash
python3 -m pip install -r requirements.txt
```

`EXP15.py` saves its segmentation plot as `EXP15_segmentation.png` in the current
working directory. Other experiments print model metrics to the terminal.
