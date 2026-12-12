---
title: Robust HAR
emoji: 🏃
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
---

# Robust Human Activity Recognition

Live demo of our Pattern Recognition & Neural Networks project (Cairo University): a LightGBM
pipeline that classifies smartphone sensor feature vectors (561 values) into six activities and
is trained to stay accurate on unseen phones (calibration offsets, sensitivity differences,
drift, noise).

The model runs entirely in your browser (Pyodide, Python in WebAssembly): nothing you upload
leaves your computer.
The first visit takes a little while to download Python and the model.

Upload test-format CSV files (header `0..560`, one row each) or one CSV with many rows. A
`target` column, if present, is used to mark each prediction correct or wrong. The "Simulate a
miscalibrated phone" panel damages a block of columns before prediction, to show that
predictions hold.
