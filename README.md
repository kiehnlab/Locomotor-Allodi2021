# README #

## Erratum (Updated 20/12/2026)

Due to an unfortunate error, the initially published data for all box plots Figure 8 (panels: J, K, P, Q, V, W, AB, AC) were overwritten by the previously simulated placeholder data.

We have now corrected this mistake. This correction does not change any of the conclusions in the paper; only the particular statistics of the results are different. To prove the provenance of the results, we now provide the video files tracked using DeepLabCut, corresponding keypoint labels, and the data for the stick figures. The updated script uses these raw data to compute the final data used in the box plots of Figure 8. 

### How to reproduce these results

* Download the raw data from this [archive](https://sid.erda.dk/share_redirect/a6cxZ283yy)
* Extract the zip file
* Run the following script

```
python groupLateral.py --data raw_data_for_lateral_analaysis

```

## Overview

This repository consists of Python source code used for the bulk of treadmill analysis in
"[“Locomotor deficits in a mouse model of ALS are paralleled by loss of
V1-interneuron connections onto fast motor neurons”](https://www.biorxiv.org/content/10.1101/2020.06.23.166389v1)", I. Allodi et al. 2021

![Treadmill analysis](utils/analysis.gif)

### How do I get set up? ###

* Python 3.7
* python main.py --data PATH_TO_VIDEOS


### Who do I talk to? ###

* iallodi@sund.ku.dk, raghav@di.ku.dk, ole.kiehn@sund.ku.dk

