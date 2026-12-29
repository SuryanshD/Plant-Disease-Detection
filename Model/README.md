# Model weights

The app expects the trained weights here as `Plant_Disease_Detection_Model_VGG.pth`. The file
(538 MB) is too large for this repository, so download it from the original project repository:

https://github.com/surajsajwan00/Plant-Disease-Detection/tree/main/Model

Check the download:

| | |
|---|---|
| Size | 537,676,898 bytes |
| SHA-256 | `b5fac17a904d83689b2d358c32ee9ec527fe99a92774a231b52c8face861437d` |

```bash
shasum -a 256 Model/Plant_Disease_Detection_Model_VGG.pth
```

`*.pth` files in this folder are gitignored, so the weights won't be committed by accident.
