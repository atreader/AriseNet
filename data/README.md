# AVIID Annotations

## Contents

- `aviid_yolo_labels.tgz`: 3216 YOLO labels (`labels/train` 2170, `labels/val` 242, `labels/test` 804)
- `splits/train_ids.txt` (2170), `splits/val_ids.txt` (242), `splits/test_ids.txt` (804)

## Layout

```
AVIID/
├── rgb/
│   ├── trainA/  # 2170 visible images
│   ├── valA/    # 242 visible images
│   └── testA/   # 804 visible images
├── ir/
│   ├── trainB/  # 2170 infrared images
│   ├── valB/    # 242 infrared images
│   └── testB/   # 804 infrared images
└── labels/
    ├── train/   # 2170 txt
    ├── val/     # 242 txt
    └── test/    # 804 txt
```

## Label format

YOLO: `<class> <x_center> <y_center> <width> <height>`, normalized to [0, 1]; class 0 = object.
