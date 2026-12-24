# WDNet

**WDNet: A Novel Wavelet-Guided Hierarchical Diffusion Network for Multi-Target Segmentation in Colonoscopy Images**


## Introduction

This repository provides a PyTorch implementation of WDNet, a wavelet-guided hierarchical diffusion network for multi-target segmentation in colonoscopy images.

WDNet integrates wavelet decomposition, dual-stream hierarchical feature aggregation, and diffusion feature refinement to capture both global contextual information and fine-grained spatial details. The proposed framework enables simultaneous segmentation of polyps and surgical instruments in complex endoscopic environments.

## Requirements

- Python 3.10
- PyTorch
- PyTorch Lightning
- NumPy
- OpenCV
- PyWavelets
- pycocotools

Install the required dependencies:

```bash
pip install -r requirements.txt
```


## Citation

If you find our work useful in your research, please consider citing our paper:

```bibtex
@inproceedings{he2025wdnet,
  title     = {{WDNet}: A Novel Wavelet-Guided Hierarchical Diffusion Network for Multi-Target Segmentation in Colonoscopy Images},
  author    = {He, Dongdong and Ma, Fang and Liu, Ziteng and Yin, Xunhai and Liu, Hao and Gao, Wenpeng and Zhang, Chenghong and Fu, Yili},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025},
  series    = {Lecture Notes in Computer Science},
  volume    = {15969},
  pages     = {625--635},
  year      = {2025},
  publisher = {Springer Nature Switzerland},
  doi       = {10.1007/978-3-032-05127-1_60}
}
```

## License

This project is available for academic research and educational purposes only. Commercial use requires prior permission from the authors.

## Contact

If you have any questions regarding this work, please feel free to contact us at 23b928029@stu.hit.edu.cn.
