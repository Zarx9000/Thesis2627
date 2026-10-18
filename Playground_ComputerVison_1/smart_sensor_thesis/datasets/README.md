# datasets/

Data goes here (not in git). Only the folders of the sources you use are needed.
The KITTI drive already in `../data/kitti_raw/` is found automatically, so the default
run needs nothing extra.

| Folder | Download | Used for |
|---|---|---|
| `kitti_raw/2011_09_26/2011_09_26_drive_0005_sync/` | [KITTI raw](https://www.cvlibs.net/datasets/kitti/raw_data.php): drive [synced+rectified] + calib zip | 10 Hz video, LiDAR occupancy ground truth (default source) |
| `cityscapes/leftImg8bit/val/...`, `cityscapes/gtFine/val/...`, `cityscapes/camera/val/...` | [cityscapes-dataset.com](https://www.cityscapes-dataset.com/downloads/): `leftImg8bit_trainvaltest.zip`, `gtFine_trainvaltest.zip`, `camera_trainvaltest.zip` (optional: `leftImg8bit_sequence_trainvaltest.zip` for events) | segmentation mIoU, occupancy from the GT mask |
| `bdd100k/images/100k/val/...`, `bdd100k/labels/det_20/det_val.json` | [bdd-data.berkeley.edu](https://bdd-data.berkeley.edu/): 100K images + detection labels | detection mAP@0.5 |
| `dsec/<sequence>/images/...`, `dsec/<sequence>/events/left/events.h5` | [dsec.ifi.uzh.ch](https://dsec.ifi.uzh.ch/dsec-datasets/download/): one train sequence (images + events), `pip install h5py hdf5plugin` | real event stream (R1) |
| `my_images/` | any folder of frames | your own recordings, no ground truth |

All need a (free) account and are not ours to redistribute.
