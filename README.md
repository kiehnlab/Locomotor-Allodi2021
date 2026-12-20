# README #

## Erratum (Updated 20/12/2026)

Due to an unfortunate error, the initially published data for all the box plots in Figure 8 (panels: J, K, P, Q, V, W, AB, AC) were overwritten by previously simulated placeholder data.

We have now corrected this mistake. This correction does not change any of the conclusions in the paper; only the particular statistics of the results are different. To prove the provenance of the results, we now provide the video files tracked using DeepLabCut, corresponding keypoint labels, and the data for the stick figures. The updated script uses these raw data to compute the final data used in the box plots of Figure 8. 

We are currently in the process of getting the erratum assessed by the journal following their post publication guidelines.

### How to reproduce these results

1. Install the requirements: `pip install -r requirements.txt`
2. Download the raw data from this [archive](https://sid.erda.dk/share_redirect/dQ4FDujlEf) and extract the zip file.
3. Run the statistics for Figure 8:

```
python group/groupLateral.py --data raw_data_lateral_analysis/
```

This reads the joint-angle files in `raw_data_lateral_analysis/<group>/all_profiles/*.npy`
(groups: `WT`, `SOD1`, `Before_CNO`, `After_CNO`), takes the max-min angle of the first 15 step cycles of each animal,
and writes the data for the box plots to `raw_data_lateral_analysis/lateral_data_<joint>.xlsx`
(hip, knee, ankle, foot). It also prints the t-tests (WT vs SOD1 and Before vs After CNO).

### Regenerating the inputs of groupLateral.py

If you want to regenerate the joint-angle files (and the stick figures) from the DeepLabCut tracks
in the raw data, run `main.py` once for each group, and then run `groupLateral.py` as above:

```
for g in WT SOD1 Before_CNO After_CNO; do
  python main.py --lateral --compute_stats --scale 5 --data raw_data_lateral_analysis/$g/
done
python group/groupLateral.py --data raw_data_lateral_analysis/
```

`main.py` reads the videos in `<group>/lateral/*.avi` and the tracks in `<group>/labels/*.h5`, and writes
`<group>/all_profiles/<video>.npy` (angles), `<video>.pdf` (stick figure) and `statistics.csv`
(overwriting the files that came with the raw data). The `--scale` value (5 here) changes the angles, so keep it as shown.

Raw data layout (`<group>` is each of the four groups):

```
raw_data_lateral_analysis/<group>/
  lateral/        videos (.avi)
  labels/         DeepLabCut tracks (.h5, .pickle)
  labeled_videos/ videos with the tracked markers drawn on them (optional, not read by the scripts)
  all_profiles/   joint-angle files (.npy) and stick figures (.pdf); the input of groupLateral.py
```

Running `main.py` also needs `exiftool` (e.g. `sudo apt install libimage-exiftool-perl`), which `pyexifinfo` calls.

---
---

## Overview (From 23/03/2021)

This repository consists of Python source code used for the bulk of treadmill analysis in
"[“Locomotor deficits in a mouse model of ALS are paralleled by loss of
V1-interneuron connections onto fast motor neurons”](https://www.biorxiv.org/content/10.1101/2020.06.23.166389v1)", I. Allodi et al. 2021

![Treadmill analysis](utils/analysis.gif)

### How do I get set up? ###

* Python 3.7
* python main.py --data PATH_TO_VIDEOS


### Who do I talk to? ###

* iallodi@sund.ku.dk, raghav@di.ku.dk, ole.kiehn@sund.ku.dk

