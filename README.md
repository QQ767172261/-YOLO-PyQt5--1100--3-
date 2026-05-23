![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a29d98d62f984863aeaef4df18cd7b2f.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c008162c4f4b4c8ba127f5e20904ac63.png)
桥梁钢缆缺陷目标检测数据集
1100张
3种检测目标：
'Slippage'：滑移
'corrosion'：腐蚀
'crack'：裂纹
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9a2d4715f1944fc5a0b64e0d62c973c3.png)

带标注 -YOLO格式 可直接用于YOLO系列目标检测算法模型训练

好的，让我们继续讨论如何使用桥梁钢缆缺陷目标检测数据集进行YOLO系列模型的训练，并进一步探讨如何将训练好的模型集成到一个PyQt5应用中。

### 1. 数据准备

#### 1.1. 组织数据
确保你的数据按照以下结构组织：
```
dataset/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```

#### 1.2. 创建数据配置文件
创建一个`data.yaml`文件来配置数据集：
```yaml
train: ./dataset/images/train
val: ./dataset/images/val
test: ./dataset/images/test

nc: 3  # 类别数量（滑移、腐蚀、裂纹）
names: ['slippage', 'corrosion', 'crack']  # 类别名称

# 下载数据集
download: ''
```

### 2. 安装YOLOv5
确保你已经克隆并安装了YOLOv5仓库：
```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
```

### 3. 训练模型

#### 3.1. 配置训练
使用YOLOv5进行目标检测。以下是一个示例命令：
```bash
python train.py --data ./dataset/data.yaml --img 640 --batch 16 --epochs 100 --name yolov5_custom --weights yolov5s.pt
```

#### 3.2. 微调模型
如果你想微调一个预训练模型，可以指定模型路径：
```bash
python train.py --data ./dataset/data.yaml --img 640 --batch 16 --epochs 100 --name yolov5_custom --weights yolov5s.pt
```

### 4. 评估模型

#### 4.1. 运行评估
在验证集上评估训练好的模型：
```bash
python val.py --data ./dataset/data.yaml --weights runs/train/yolov5_custom/weights/best.pt
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/02fb7c6ce77b456fa34bf485dff61f1f.png)

#### 4.2. 可视化结果
你可以使用`val`命令的`--save`标志来可视化结果：
```bash
python val.py --data ./dataset/data.yaml --weights runs/train/yolov5_custom/weights/best.pt --save
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/42b5df6b3b1a425ab81d3298dd7b7864.png)

### 5. 使用PyQt5构建系统

#### 5.1. 安装PyQt5
```bash
pip install PyQt5
```

#### 5.2. 创建PyQt5应用
创建一个简单的PyQt5应用来展示检测结果。

```python
import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QLabel, QPushButton, QFileDialog
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt
import cv2
import numpy as np
import torch

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.model = torch.hub.load('ultralytics/yolov5', 'custom', path='runs/train/yolov5_custom/weights/best.pt')

    def initUI(self):
        self.setWindowTitle('桥梁钢缆缺陷检测')
        self.setGeometry(100, 100, 800, 600)

        layout = QVBoxLayout()

        self.image_label = QLabel(self)
        layout.addWidget(self.image_label)

        self.load_button = QPushButton('加载图片', self)
        self.load_button.clicked.connect(self.load_image)
        layout.addWidget(self.load_button)

        self.setLayout(layout)

    def load_image(self):
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.ExistingFile)
        if file_dialog.exec_():
            file_name = file_dialog.selectedFiles()[0]
            self.image_label.setPixmap(QPixmap(file_name))
            self.detect_defects(file_name)

    def detect_defects(self, file_name):
        img = cv2.imread(file_name)
        results = self.model(img)
        detections = results.pandas().xyxy[0]
        for _, row in detections.iterrows():
            x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, row['name'], (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width, channel = img.shape
        bytes_per_line = 3 * width
        q_img = QImage(img.data, width, height, bytes_per_line, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(q_img))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 6. 其他建议

- **数据增强**：使用数据增强技术来提高模型的鲁棒性。
- **模型集成**：集成多个模型以提高性能。
- **模型量化**：量化模型以适应边缘设备。

### 7. 示例代码

#### 7.1. 数据预处理示例
```python
import cv2
import os

def resize_images(input_dir, output_dir, size=(640, 640)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            img = cv2.imread(img_path)
            img_resized = cv2.resize(img, size)
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, img_resized)

# 示例用法
resize_images('./dataset/images/train', './dataset/images/train_resized')
```

### 8. 运行和调试

确保你的环境配置正确，并且所有依赖项都已安装。运行PyQt5应用时，确保模型文件路径正确，并且数据集路径正确。

