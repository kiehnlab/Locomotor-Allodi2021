import numpy as np
import glob
import argparse
from scipy import stats
import pandas as pd

groups=['WT/','SOD1/','Before_CNO/','After_CNO/']
group_names=[f[:-1].replace('_',' ') for f in groups]
joints = ['hip','knee','ankle','foot']

##### MAIN ##########
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=str,
                    default='/home/raghav/erda/Roser_project/Tracking/LATERAL_videos/paper_videos/',
                    help='Path to processed angle files.')
parser.add_argument('--steps', type=int, default=15,help='Number of steps per animal')
parser.add_argument('--seed', type=int, default=10,help='Number of steps per animal')

args = parser.parse_args()
np.random.seed(args.seed)

gAngles = {}
dAngles = {}
for gIdx in range(len(groups)):
    g = groups[gIdx]
    print("Processing "+g)
    files = sorted(glob.glob(args.data+g+'all_profiles/*.npy'))
    print("Found %d animals"%len(files))
    lAngles = []
    dAngs = []
    for f in files:
        angles = np.load(f)
        angles = np.array(angles)
        ### Check ankle angle for differences
        minAng = angles.min(2)
        maxAng = angles.max(2)
        dAng = maxAng-minAng
        dAng[dAng > 120] = 120

        ### Use the first args.steps angles
        angles = angles[:,:args.steps]
        dAng = dAng[:,:args.steps]

        dAngs.append(dAng.mean(axis=1))
        lAngles.append(angles)
    lAngles = np.array(lAngles)
    dAngs = np.stack(dAngs,axis=-1).reshape(4,-1)
    gAngles[group_names[gIdx]] = lAngles
    dAngles[group_names[gIdx]] = dAngs

for j in range(len(joints)):
    
    boxData = [dAngles[g][j] for g in group_names]

    mSize = np.max([boxData[i].shape[0] for i in range(len(boxData))])
    df = pd.DataFrame(columns=group_names,index=np.arange(mSize))

    for gIdx in range(len(group_names)):
        df.loc[:len(boxData[gIdx])-1, group_names[gIdx]] = boxData[gIdx]
    df.to_excel(args.data+'lateral_data_'+joints[j]+'.xlsx')
    print('#### '+joints[j]+' ####')
    _,pval = stats.ttest_ind(boxData[0],boxData[1])
    print('WT vs SOD1: %.4f' % pval)
    _,pval=stats.ttest_ind(boxData[2],boxData[3])
    print('Before-CNO vs After-CNO: %.4f' %pval)

