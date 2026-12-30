# Shortcut Learning in Neural Networks

A small experiment on whether a neural network learns the shape of a handwritten digit or relies on an artificial visual cue instead.

Two neural networks are trained on the same handwritten digits. One always sees a marker whose location matches the digit's label. The other sees a marker placed randomly. Both have the same architecture and training settings.

The models are tested on 1,797 separate digits with matching, random, incorrect or removed markers. A marker-only test checks what happens when the digit itself is removed. The experiment is repeated using three random seeds.

## Results

The model trained with matching markers achieved 100% accuracy when the marker was correct. Its accuracy fell to 0% when the marker indicated the wrong digit. It followed the incorrect marker every time. With the marker removed, its average accuracy was 88.1%.

The random-marker model was much less sensitive to marker location, averaging 94.7% accuracy with incorrect markers and 94.9% when they were removed.

![Accuracy comparison](results/accuracy.png)

Bars show the mean across three runs, dots show the individual runs, and the dashed line marks 10% accuracy (uniform guessing).

![Example predictions](results/examples.png)

## Technologies

Python - main programming language

PyTorch - neural network training

NumPy and Matplotlib - data processing and visualization

## Running the project

Install Python 3.10–3.12 and run:

```
python -m pip install -r requirements.txt
python experiment.py
python -m unittest discover -s tests
```

The original train and test data are included. Results are saved in the results folder. The reference run used PyTorch 2.7.1 on a CPU.

## Limitations

The markers are artificial and intentionally encode the correct label during one training condition. The 100% score is not evidence of a better digit classifier. This experiment tests a small network under controlled conditions and does not establish how all neural networks or human vision behave.

## Data

Alpaydin and Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original 3,823 training and 1,797 test examples are included; the pixel values are normalized and the markers are added by the script.

Background reading: Geirhos et al. (2020), [Shortcut learning in deep neural networks](https://doi.org/10.1038/s42256-020-00257-z).

