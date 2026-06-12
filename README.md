# 升级版阳光玫瑰 TSS / TA 预测系统

功能：

1. 图像模式：上传果粒图片，提取椭圆环带颜色特征，支持 PLSR / SVR / RF / NN / CNN 多模型预测。
2. Lab 模式：输入 maturity(1-7)、L*、a*、b*、time，支持 Linear / SVR / RF / NN 多模型预测。
3. 前端支持输入模式切换、模型选择、多模型对比、拖拽上传、图片预览、loading 动画、结果卡片展示。

## 安装

```bash
pip install -r requirements.txt
```

## 训练模型

请先修改两个训练脚本中的数据路径：

- `train_image_models.py`
- `train_lab_models.py`

然后运行：

```bash
python train_image_models.py
python train_lab_models.py
```

## 启动网页

```bash
python app.py
```

浏览器访问：

```text
http://127.0.0.1:5000
```

## 说明

- Lab 模式 maturity 固定为 1-7。
- 当前版本不包含结果解释模块。
- CNN 使用 sklearn MLPRegressor 作为轻量替代占位，便于 Flask 部署；如已有 PyTorch/Keras CNN，可替换 `train_image_models.py` 中对应训练部分。
